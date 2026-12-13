"""Replay pre-tokenized agent sessions (from prepare_traces.py) against a
vLLM-compatible /v1/completions server.

Each session runs its turns strictly in order: turn N is sent pre_gap[N]
seconds after turn N-1's last token, with max_tokens = output_length and
ignore_eos so decode work matches the original trace. Sessions are admitted
either closed-loop (--concurrency N active sessions) or open-loop
(--session-rate, Poisson arrivals).

Every request carries Continuum's fields: job_id, is_last_step and
this_func_call (the tool the original agent called next; "" = none).

Tool gaps come from the trace itself (--gap-model trace) or are resampled
per tool kind from a real-world latency model (--gap-model <json> from
build_gap_model.py). Resampling is a deterministic function of
(--gap-seed, session_id, turn), so every policy and machine sees the same gaps.

Outputs in --out: requests.jsonl, sessions.jsonl, summary.json (incl. a
manifest of trace / gap-model checksums and client environment).
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time

import aiohttp

COUNTERS = ("prefix_cache_queries", "prefix_cache_hits", "num_preemptions",
            "prompt_tokens", "generation_tokens", "request_success")


def load_sessions(path, source, max_context, max_output, min_turns):
    sessions = []
    with gzip.open(path, "rt") as f:
        for line in f:
            s = json.loads(line)
            if source != "all" and s["source"] != source:
                continue
            turns = []
            for t in s["turns"]:
                out = min(t["output_length"], max_output) if max_output else t["output_length"]
                out = max(out, 1)
                if max_context and t["prompt_len"] + out > max_context:
                    break  # truncate: later turns only grow
                turns.append({**t, "output_length": out})
            if len(turns) >= min_turns:
                sessions.append({**s, "turns": turns})
    return sessions


# Trace tool name -> gap-model kind. None = no tool executed (bookkeeping /
# no-op turns): keep the trace's own gap.
NO_TOOL = {None, "think", "task_tracker:plan", "task_tracker:view", "update_plan"}


def tool_kind(tool):
    if tool in NO_TOOL:
        return None
    if tool.startswith("str_replace_editor:"):
        sub = tool.split(":", 1)[1]
        return {"view": "read", "create": "write"}.get(sub, "edit")
    if tool.startswith("web_browser_") or tool in {"fetch", "web_fetch"}:
        return "web"
    return {"write": "write", "apply_patch": "edit"}.get(tool, "shell")  # bash first words, bash, python, execute_ipython_cell, exec:*, ...


def resample_gaps(sessions, model, seed, cap):
    """Replace pre_gap[i] with a draw for the kind of the tool called after turn i-1."""
    for s in sessions:
        for i in range(1, len(s["turns"])):
            t, kind = s["turns"][i], tool_kind(s["turns"][i - 1]["tool"])
            t["pre_gap_trace"], t["gap_kind"] = t["pre_gap"], kind
            if kind is None:
                continue
            h = hashlib.sha256(f"{seed}|{s['session_id']}|{i}".encode()).digest()
            u = int.from_bytes(h[:8], "big") / 2**64
            qs = model["kinds"][kind]["quantiles"]
            x = u * (len(qs) - 1)
            lo = int(x)
            gap = qs[lo] + (qs[min(lo + 1, len(qs) - 1)] - qs[lo]) * (x - lo)
            t["pre_gap"] = min(gap, cap) if cap else gap


def sha256_file(path, decompress=False):
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if decompress else open(path, "rb")) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shipped_commit(root):
    """Commit of the archive infra/fetch_src.sh installed (VMs have no .git)."""
    try:
        return open(os.path.join(root, "..", ".team10-commit")).read().strip()
    except OSError:
        return None


def client_manifest(args):
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
        "python": sys.version.split()[0], "argv": sys.argv,
        "project_git_commit": sh(["git", "-C", root, "rev-parse", "HEAD"]) or shipped_commit(root),
        # uncommitted code/docs changes; run outputs under runs/ don't count
        "project_git_dirty": bool(sh(["git", "-C", root, "status", "--porcelain", "--", ".", ":!runs"])),
        # content hash of the decompressed trace (gzip headers carry mtimes)
        "trace": {"path": args.trace, "sha256_content": sha256_file(args.trace, decompress=True)},
        "gap_model": ({"path": args.gap_model, "sha256": sha256_file(args.gap_model),
                       "source": json.load(open(args.gap_model))["source"]}
                      if args.gap_model != "trace" else "trace"),
    }


async def server_block_size(http, base_url):
    """KV block size from vLLM's cache_config_info metric (TPU picks its own page size)."""
    text = await (await http.get(f"{base_url}/metrics")).text()
    m = re.search(r'^vllm:cache_config_info{[^}]*\bblock_size="(\d+)"', text, re.M)
    if not m:
        raise SystemExit("could not read block_size from /metrics; pass --block-size")
    return int(m.group(1))


async def scrape(http, base_url):
    text = await (await http.get(f"{base_url}/metrics")).text()
    out = {}
    for name in COUNTERS:
        vals = re.findall(rf"^vllm:{name}_total{{[^}}]*}} ([0-9.e+]+)$", text, re.M)
        out[name] = sum(float(v) for v in vals) if vals else None
    return out


async def kv_usage(http, base_url):
    """Fraction of KV blocks in use (pinned caches count; freed-but-cached blocks don't)."""
    text = await (await http.get(f"{base_url}/metrics")).text()
    m = re.search(r"^vllm:(?:kv|gpu)_cache_usage_perc{[^}]*} ([0-9.e+-]+)$", text, re.M)
    return float(m.group(1)) if m else None


async def complete(http, args, prompt_ids, max_tokens, job_id, is_last, tool):
    body = {
        "model": args.model, "prompt": prompt_ids, "max_tokens": max_tokens,
        "min_tokens": max_tokens, "ignore_eos": True, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
        "job_id": job_id, "is_last_step": is_last, "this_func_call": tool,
    }
    for attempt in range(2):
        t0 = time.time()
        ttft, usage, started = None, None, False
        try:
            async with http.post(f"{args.base_url}/v1/completions", json=body) as r:
                started = True
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
                async for raw in r.content:
                    line = raw.decode().strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if ttft is None and chunk.get("choices") and chunk["choices"][0].get("text"):
                        ttft = time.time() - t0
                    if chunk.get("usage"):
                        usage = chunk["usage"]
            if not usage or usage.get("completion_tokens") != max_tokens or usage.get("prompt_tokens") != len(prompt_ids):
                raise RuntimeError(f"unexpected token counts: {usage}, expected {len(prompt_ids)} + {max_tokens}")
            return t0, ttft, time.time(), usage
        except aiohttp.ServerDisconnectedError:
            # A pooled keep-alive connection the server had just closed: the request never reached
            # vLLM (no response at all), so sending it again is safe. Seen once at the end of
            # v5e_cost_trace c16 (both policies, same turn).
            if started or attempt:
                raise


async def run_session(http, args, s, req_log, sess_log):
    job_id = f"{s['session_id']}#{args.tag}"
    ids, n = [], len(s["turns"])
    t_start = time.time()
    last_end = t_start
    gap_total = 0.0
    recs = []
    for i, t in enumerate(s["turns"]):
        if i > 0:
            gap = t["pre_gap"] * args.time_scale
            gap_total += gap
            await asyncio.sleep(max(0.0, last_end + gap - time.time()))
        ids = ids[: t["prefix_len"]] + t["new_ids"]
        is_last = i == n - 1
        ideal = args.oracle.lookup_and_insert(ids)
        try:
            t0, ttft, t1, usage = await complete(
                http, args, ids, t["output_length"], job_id, is_last, t["tool"] or "")
        except Exception as e:  # noqa: BLE001 - record and end this session
            req_log.write(json.dumps({"job_id": job_id, "turn": i, "error": str(e)}) + "\n")
            break
        last_end = t1
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        rec = {"job_id": job_id, "turn": i, "send": t0, "ttft": ttft, "e2e": t1 - t0,
               "prompt_tokens": len(ids), "cached_tokens": cached,
               "ideal_cached_tokens": ideal, "output_tokens": t["output_length"],
               "pre_gap": t["pre_gap"] * args.time_scale if i else 0.0, "tool": t["tool"],
               "pre_gap_trace": t.get("pre_gap_trace", t["pre_gap"]) if i else 0.0,
               "gap_kind": t.get("gap_kind")}
        recs.append(rec)
        req_log.write(json.dumps(rec) + "\n")
    t_end = time.time()
    srec = {"job_id": job_id, "source": s["source"], "turns": len(recs), "planned_turns": n,
            "start": t_start, "end": t_end, "jct": t_end - t_start, "gap_time": gap_total,
            "service_time": t_end - t_start - gap_total,
            "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
            "cached_tokens": sum(r["cached_tokens"] for r in recs)}
    sess_log.write(json.dumps(srec) + "\n")
    req_log.flush(); sess_log.flush()
    return srec


class InfiniteCacheOracle:
    """Prefix cache that never evicts, shared by all sessions in the run and
    block-aligned like vLLM: tokens count as cached only in whole blocks, and
    the final prompt token is always recomputed."""

    def __init__(self, block_size):
        self.bs, self.seen = block_size, set()

    def lookup_and_insert(self, ids):
        h, hit, hits = None, True, 0
        for k in range(len(ids) // self.bs):
            h = hash((h, tuple(ids[k * self.bs:(k + 1) * self.bs])))
            if hit and h in self.seen:
                hits += self.bs
            else:
                hit = False
                self.seen.add(h)
        return min(hits, (len(ids) - 1) // self.bs * self.bs)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


async def main_async(args):
    sessions = load_sessions(args.trace, args.source, args.max_context, args.max_output, args.min_turns)
    random.Random(args.seed).shuffle(sessions)
    sessions = sessions[: args.num_sessions]
    if args.gap_model != "trace":
        resample_gaps(sessions, json.load(open(args.gap_model)), args.gap_seed, args.gap_cap)
    gaps = [t["pre_gap"] * args.time_scale for s in sessions for t in s["turns"][1:]]
    print(f"{len(sessions)} sessions, {sum(len(s['turns']) for s in sessions)} turns, "
          f"gaps ({args.gap_model}): mean {statistics.mean(gaps):.2f}s, "
          f"p90 {pct(gaps, .9):.2f}s, total {sum(gaps) / 60:.1f} min")
    manifest = client_manifest(args)
    os.makedirs(args.out, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        if args.block_size is None:
            args.block_size = await server_block_size(http, args.base_url)
        args.oracle = InfiniteCacheOracle(args.block_size)
        manifest["server_block_size"] = args.block_size
        if args.warmup:
            await complete(http, args, list(range(1000, 2000)), 16, "warmup", True, "")
        # Start from a cold prefix cache (needs VLLM_SERVER_DEV_MODE=1 on the server).
        r = await http.post(f"{args.base_url}/reset_prefix_cache")
        if r.status != 200:
            raise RuntimeError(f"could not reset prefix cache (HTTP {r.status})")
        before = await scrape(http, args.base_url)
        req_log = open(os.path.join(args.out, "requests.jsonl"), "w")
        sess_log = open(os.path.join(args.out, "sessions.jsonl"), "w")
        t0 = time.time()

        if args.session_rate:
            rng = random.Random(args.seed + 1)
            tasks = []
            for s in sessions:
                tasks.append(asyncio.create_task(run_session(http, args, s, req_log, sess_log)))
                await asyncio.sleep(rng.expovariate(args.session_rate))
            results = await asyncio.gather(*tasks)
        else:
            sem = asyncio.Semaphore(args.concurrency)

            async def gated(s):
                async with sem:
                    return await run_session(http, args, s, req_log, sess_log)
            results = await asyncio.gather(*(gated(s) for s in sessions))

        wall = time.time() - t0
        after = await scrape(http, args.base_url)
        req_log.close(); sess_log.close()
        # Memory check: every agent is done, so once the longest TTL has run out no cache should
        # still be held. kv_usage_end is right after the last turn; kv_usage_settled after the wait.
        kv_end = await kv_usage(http, args.base_url)
        await asyncio.sleep(args.settle)
        kv_settled = await kv_usage(http, args.base_url)

    delta = {k: (after[k] - before[k]) if None not in (after[k], before[k]) else None for k in COUNTERS}
    reqs = [json.loads(l) for l in open(os.path.join(args.out, "requests.jsonl"))]
    ok = [r for r in reqs if "error" not in r]
    jcts = [r["jct"] for r in results]
    svc = [r["service_time"] for r in results]
    ptok = sum(r["prompt_tokens"] for r in ok)
    ctok = sum(r["cached_tokens"] for r in ok)
    ideal = sum(r["ideal_cached_tokens"] for r in ok)
    summary = {
        "args": {k: v for k, v in vars(args).items() if k != "oracle"},
        "manifest": manifest,
        "wall_time": wall, "sessions": len(results),
        "requests_ok": len(ok), "requests_failed": len(reqs) - len(ok),
        "jct_mean": statistics.mean(jcts), "jct_p50": pct(jcts, .5), "jct_p90": pct(jcts, .9),
        "jct_p99": pct(jcts, .99),
        "service_mean": statistics.mean(svc), "service_p90": pct(svc, .9),
        "ttft_mean": statistics.mean(r["ttft"] for r in ok if r["ttft"] is not None),
        "ttft_p50": pct([r["ttft"] for r in ok if r["ttft"] is not None], .5),
        "ttft_p90": pct([r["ttft"] for r in ok if r["ttft"] is not None], .9),
        "prompt_tokens": ptok, "cached_tokens": ctok,
        "cache_hit_rate": ctok / ptok if ptok else None,
        "ideal_cache_hit_rate": ideal / ptok if ptok else None,
        # cached tokens vs. a never-evicting cache (1.0 = no reuse lost to eviction)
        "reuse_efficiency": ctok / ideal if ideal else None,
        "prefill_tokens_computed": ptok - ctok,
        # prefill computed vs. what a never-evicting cache would compute
        "prefill_amplification": (ptok - ctok) / (ptok - ideal) if ptok > ideal else None,
        "server_counters_delta": delta,
        "kv_usage_end": kv_end, "kv_usage_settled": kv_settled, "settle_s": args.settle,
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    keys = ("wall_time", "jct_mean", "jct_p90", "service_mean", "ttft_mean", "ttft_p90",
            "cache_hit_rate", "ideal_cache_hit_rate", "reuse_efficiency", "prefill_amplification", "requests_failed")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    print("server:", delta)
    if summary["requests_failed"] or len(ok) != sum(len(s["turns"]) for s in sessions):
        raise SystemExit("incomplete replay, see requests.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="data/processed/qwen3/sessions.jsonl.gz")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen3-4B", help="served model name (infra/serve.sh: model dir)")
    ap.add_argument("--source", default="swebench", choices=["swebench", "gaia", "wildclaw", "codex", "all"])
    ap.add_argument("--num-sessions", type=int, default=20)
    ap.add_argument("--min-turns", type=int, default=5)
    ap.add_argument("--max-context", type=int, default=16384,
                    help="end a session before the first turn with prompt+output > this")
    ap.add_argument("--max-output", type=int, default=None, help="cap per-turn output tokens")
    ap.add_argument("--concurrency", type=int, default=4, help="active sessions (closed loop)")
    ap.add_argument("--session-rate", type=float, default=None, help="Poisson sessions/s (open loop)")
    ap.add_argument("--gap-model", default="trace",
                    help="'trace' = recorded pre_gap, or a gap-model JSON from build_gap_model.py")
    ap.add_argument("--gap-seed", type=int, default=0, help="seed for resampled gaps")
    ap.add_argument("--gap-cap", type=float, default=None, help="cap resampled gaps (s)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="multiply every pre_gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=None,
                    help="server KV block size for the oracle (default: read from /metrics)")
    ap.add_argument("--tag", default=None, help="suffix for job_ids; defaults to out dir name")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false")
    ap.add_argument("--settle", type=float, default=10.0,
                    help="seconds to wait after the last turn before reading KV usage again "
                         "(longer than any TTL in the run)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.tag = args.tag or os.path.basename(os.path.normpath(args.out))
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
