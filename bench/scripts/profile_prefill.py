"""Measure the recompute cost of a KV cache on this server: Continuum's Prefill-Reload(r).

Runs against an otherwise idle vLLM server (started by `serve`, which sets VLLM_SERVER_DEV_MODE
for /reset_prefix_cache) and times single requests with max_tokens=1:

  cold   prefill of L tokens with nothing cached, L on a fine grid (TPU shape buckets show
         up as steps; GPU should be smooth)
  warm   prefill of N new tokens on top of a cached P-token prefix (an agent resuming with
         part of its context still cached)

Every shape is sent once and discarded before it is timed: TPUs compile each new shape on first
use. Prompts are random token ids, so nothing is cached by accident; each measurement records
the server's cached-token count to confirm it was cold / warm as intended. A small request
(overhead_tokens) measures the fixed per-request cost (HTTP, scheduling, one decode step).

Output (JSON): server info, per-point latencies (all repeats, median), and a least-squares
quadratic fit t(L) = a + b L + c L^2 of the cold curve with its residuals -- the smooth model
the Continuum paper uses, so the residuals show how far a quadratic is from the real curve.

Usage (on a VM, see bench/profile.sh):
  python3 scripts/profile_prefill.py --out /data/results/runs/profile_<accelerator>/prefill_profile.json
"""

import argparse
import json
import os
import platform
import random
import re
import statistics
import sys
import time

import requests

# Qwen3 special tokens start at 151643; stay well inside the ordinary vocabulary.
TOKEN_LOW, TOKEN_HIGH = 1000, 150000


def get_json(base, path):
    r = requests.get(f"{base}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def server_info(base):
    models = get_json(base, "/v1/models")["data"]
    metrics = requests.get(f"{base}/metrics", timeout=30).text
    cache = {}
    m = re.search(r"^vllm:cache_config_info{([^}]*)}", metrics, re.M)
    if m:
        cache = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    try:
        version = get_json(base, "/version").get("version")
    except Exception:  # noqa: BLE001
        version = None
    return {"model": models[0]["id"], "max_model_len": models[0].get("max_model_len"),
            "vllm_version": version,
            "block_size": int(cache["block_size"]) if "block_size" in cache else None,
            "kv_cache_size_tokens": int(cache["kv_cache_size_tokens"])
            if cache.get("kv_cache_size_tokens", "None").isdigit() else None,
            "cache_config": cache}


def running_requests(base):
    text = requests.get(f"{base}/metrics", timeout=30).text
    vals = re.findall(r"^vllm:num_requests_running{[^}]*} ([0-9.e+]+)$", text, re.M)
    return sum(float(v) for v in vals)


def reset_cache(base):
    r = requests.post(f"{base}/reset_prefix_cache", timeout=60)
    if r.status_code != 200:
        sys.exit(f"/reset_prefix_cache failed (HTTP {r.status_code}); start the server with `serve` "
                 "(it sets VLLM_SERVER_DEV_MODE=1)")


def complete(base, model, ids):
    """One request, max_tokens=1. Returns (seconds, cached_tokens)."""
    body = {"model": model, "prompt": ids, "max_tokens": 1, "min_tokens": 1,
            "ignore_eos": True, "temperature": 0.0}
    t0 = time.perf_counter()
    r = requests.post(f"{base}/v1/completions", json=body, timeout=600)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    usage = r.json().get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return dt, cached


def measure_cold(base, model, length, repeats, rng):
    """Prefill of `length` tokens with an empty cache."""
    times, cached = [], []
    for i in range(repeats + 1):  # first one compiles / warms this shape; discarded
        reset_cache(base)
        ids = [rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(length)]
        dt, c = complete(base, model, ids)
        if i > 0:
            times.append(dt)
            cached.append(c)
    return {"tokens": length, "times": times, "median": statistics.median(times),
            "cached_tokens": cached}


def measure_warm(base, model, prefix, new, repeats, rng):
    """Prefill of `new` tokens after a cached `prefix`-token prefix."""
    times, cached = [], []
    for i in range(repeats + 1):
        reset_cache(base)
        head = [rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(prefix)]
        complete(base, model, head)  # populates the prefix cache
        tail = [rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(new)]
        dt, c = complete(base, model, head + tail)
        if i > 0:
            times.append(dt)
            cached.append(c)
    return {"prefix": prefix, "new": new, "times": times, "median": statistics.median(times),
            "cached_tokens": cached}


def quadratic_fit(xs, ys):
    """Least-squares y = a + b x + c x^2 (normal equations; no numpy needed)."""
    s = [sum(x ** k for x in xs) for k in range(5)]
    t = [sum(y * x ** k for x, y in zip(xs, ys)) for k in range(3)]
    m = [[s[0], s[1], s[2], t[0]], [s[1], s[2], s[3], t[1]], [s[2], s[3], s[4], t[2]]]
    for col in range(3):  # Gauss-Jordan with partial pivoting
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [a - f * b for a, b in zip(m[r], m[col])]
    a, b, c = (m[i][3] / m[i][i] for i in range(3))
    pred = [a + b * x + c * x * x for x in xs]
    resid = [y - p for y, p in zip(ys, pred)]
    # Relative error only where prefill time is meaningful (>= 10% of the largest), so tiny
    # prompts near the overhead floor don't dominate.
    floor = 0.1 * max(ys)
    return {"a": a, "b": b, "c": c,
            "residuals": resid,
            "max_abs_residual": max(abs(r) for r in resid),
            "max_rel_residual": max((abs(r) / y for r, y in zip(resid, ys) if y >= floor), default=0.0)}


def grid(lo, hi, step):
    return list(range(lo, hi + 1, step))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cold-step", type=int, default=256,
                    help="spacing of the cold grid in tokens (fine, so TPU steps are visible)")
    ap.add_argument("--max-tokens-cold", type=int, default=None,
                    help="largest cold prompt (default: server max_model_len - 1)")
    ap.add_argument("--prefixes", default="1024,4096,8192,12288")
    ap.add_argument("--new", default="16,64,128,256,512,1024,2048,4096")
    ap.add_argument("--overhead-tokens", type=int, default=16)
    ap.add_argument("--skip-warm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    info = server_info(base)
    if running_requests(base) > 0:
        sys.exit("server is busy (num_requests_running > 0); profile an idle server")
    model = info["model"]
    limit = (info["max_model_len"] or 16384) - 1  # leave room for the one generated token
    max_cold = min(args.max_tokens_cold or limit, limit)
    rng = random.Random(args.seed)
    print(f"profiling {model}: max_model_len {info['max_model_len']}, block size {info['block_size']}, "
          f"KV cache {info['kv_cache_size_tokens']} tokens", flush=True)

    t_start = time.time()
    overhead = measure_cold(base, model, args.overhead_tokens, args.repeats, rng)
    print(f"overhead ({args.overhead_tokens} tokens): {overhead['median'] * 1e3:.1f} ms", flush=True)

    cold = []
    for length in grid(args.cold_step, max_cold, args.cold_step):
        p = measure_cold(base, model, length, args.repeats, rng)
        cold.append(p)
        print(f"cold L={length:6d}: {p['median'] * 1e3:8.1f} ms", flush=True)

    warm = []
    if not args.skip_warm:
        for prefix in (int(x) for x in args.prefixes.split(",")):
            for new in (int(x) for x in args.new.split(",")):
                if prefix + new > limit:
                    continue
                p = measure_warm(base, model, prefix, new, args.repeats, rng)
                warm.append(p)
                print(f"warm P={prefix:6d} N={new:5d}: {p['median'] * 1e3:8.1f} ms "
                      f"(cached {statistics.median(p['cached_tokens']):.0f})", flush=True)

    # Fit on prefill time net of the fixed per-request overhead.
    xs = [p["tokens"] for p in cold]
    ys = [max(p["median"] - overhead["median"], 0.0) for p in cold]
    fit = quadratic_fit(xs, ys) if len(xs) >= 3 else None
    if fit:
        print(f"quadratic fit (net of overhead): a={fit['a'] * 1e3:.2f} ms, b={fit['b'] * 1e6:.3f} us/token, "
              f"c={fit['c'] * 1e9:.4f} ns/token^2; max residual {fit['max_abs_residual'] * 1e3:.1f} ms "
              f"({100 * fit['max_rel_residual']:.1f}%)", flush=True)

    leaked = [p["tokens"] for p in cold if max(p["cached_tokens"]) > 0]
    if leaked:
        print(f"WARNING: cold measurements with cached tokens at L={leaked}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
        "duration_s": time.time() - t_start, "args": vars(args), "server": info,
        "overhead": overhead, "cold": cold, "warm": warm,
        "cold_fit_net_of_overhead": fit,
    }, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
