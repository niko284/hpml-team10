"""Validate the simulator against real runs: re-simulate every real run under a directory with
exactly its workload arguments, then compare run-level metrics, policy effects, and per-session /
per-request values.

  python -I scripts/sim/validate.py --real runs/exp1 --sim runs/sim_exp1 \
      --timing-model data/sim/timing_rtx5080.json --json docs/sim_validation.json

Simulated runs go to <sim>/<same relative path>/replay/ (skipped if present; --force reruns), so
scripts/compare.py <sim> tabulates them like real runs. Prints markdown tables; --json writes all
numbers for scripts/sim/plot_validation.py.
"""

import argparse
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

WORKLOAD_KEYS = ["trace", "source", "num_sessions", "min_turns", "max_context", "max_output", "concurrency", "session_rate",
                 "gap_model", "gap_seed", "gap_cap", "time_scale", "seed", "block_size", "tag"]


def run_identity(run_dir, summary):
    """Campaign directories use source hashes. Older runs use policy_cN names."""
    args = summary["args"]
    for candidate in (args.get("tag") or "", os.path.basename(run_dir)):
        match = re.fullmatch(r"(.+)_c(\d+)(?:_s\d+)?", candidate)
        if match:
            if int(match[2]) != args["concurrency"]:
                raise ValueError(f"{run_dir}: conflicting concurrency")
            return match[1], args["concurrency"]
    raise ValueError(f"{run_dir}: missing policy tag")


def sim_cmd(real_summary, policy, out, timing_model, extra):
    a = real_summary["args"]
    cmd = [sys.executable, os.path.join(HERE, "simulate.py"), "--policy", policy, "--out", out,
           "--timing-model", timing_model, "--quiet"]
    for k in WORKLOAD_KEYS:
        v = a.get(k)
        if v is None or f"--{k.replace('_', '-')}" in extra:
            continue
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    # the real server's KV blocks (its measured capacity / block size), unless given explicitly
    cap, bs = real_summary.get("kv_capacity_tokens"), a.get("block_size")
    if cap and bs and "--num-gpu-blocks" not in extra:
        cmd += ["--num-gpu-blocks", str(cap // bs)]
    return cmd + extra


def check_workload(real, simulated):
    for summary in (real, simulated):
        if summary["requests_failed"]:
            raise ValueError("failed requests in validation inputs")
    for key in ("requests_ok", "sessions", "kv_capacity_tokens"):
        if real[key] != simulated[key]:
            raise ValueError(f"validation mismatch in {key}")
    for key in WORKLOAD_KEYS:
        if key not in ("trace", "gap_model") and real["args"].get(key) != simulated["args"].get(key):
            raise ValueError(f"validation mismatch in {key}")
    for kind, field in (("trace", "sha256_content"), ("gap_model", "sha256")):
        signatures = [(s["manifest"].get(kind) or {}).get(field) for s in (real, simulated)]
        if signatures[0] != signatures[1] or (kind == "trace" and not signatures[0]):
            raise ValueError(f"validation mismatch in {kind}")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def req_metrics(path):
    reqs = [json.loads(l) for l in open(path)]
    ok = [r for r in reqs if "error" not in r]
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    dec = [(r["e2e"] - r["ttft"]) / (r["output_tokens"] - 1) for r in ok
           if r["ttft"] is not None and r["output_tokens"] > 1]
    return ok, {"ttft_p50": pct(ttft, .5), "decode_ms_per_token": 1e3 * statistics.mean(dec)}


def pins(run_dir, summary):
    if "simulated" in summary:
        return summary["simulated"]["continuum_events"].get("pinned_time")
    p = os.path.join(run_dir, "scheduler_timestamps")
    if not os.path.exists(p):
        return None
    return sum(1 for v in json.load(open(p)).values() for e in v if "pinned_time" in e)


METRICS = [  # key, label, getter
    ("jct_mean", "JCT mean (s)", lambda s, m: s["jct_mean"]),
    ("jct_p90", "JCT p90 (s)", lambda s, m: s["jct_p90"]),
    ("service_mean", "service mean (s)", lambda s, m: s["service_mean"]),
    ("ttft_p50", "TTFT p50 (s)", lambda s, m: m["ttft_p50"]),
    ("ttft_p90", "TTFT p90 (s)", lambda s, m: s["ttft_p90"]),
    ("decode_ms_per_token", "decode ms/token", lambda s, m: m["decode_ms_per_token"]),
    ("reuse_efficiency", "reuse efficiency", lambda s, m: s["reuse_efficiency"]),
    ("prefill_amplification", "prefill amplification", lambda s, m: s["prefill_amplification"]),
    ("preemptions", "preemptions", lambda s, m: s["server_counters_delta"].get("num_preemptions")),
    ("pressure_p50", "pressure (p50)", lambda s, m: s["kv_demand_p50"] / s["kv_capacity_tokens"]),
    ("pins", "Continuum pins", lambda s, m: m.get("pins")),
]


def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--timing-model", default="data/sim/timing_rtx5080.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("extra", nargs="*", help="extra simulate.py args (after --)")
    args = ap.parse_args()

    runs = []
    for p in sorted(glob.glob(os.path.join(args.real, "**", "replay", "summary.json"), recursive=True)):
        run_dir = os.path.dirname(os.path.dirname(p))
        rel = os.path.relpath(run_dir, args.real)
        with open(p) as f:
            summary = json.load(f)
        policy, conc = run_identity(run_dir, summary)
        runs.append({"rel": rel, "real_dir": run_dir, "sim_dir": os.path.join(args.sim, rel),
                     "policy": policy, "conc": conc, "real": summary})

    if not runs:
        ap.error("no real replay summaries")

    todo = [r for r in runs if args.force or not os.path.exists(os.path.join(r["sim_dir"], "replay", "summary.json"))]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    def go(r):
        cmd = sim_cmd(r["real"], r["policy"], os.path.join(r["sim_dir"], "replay"), args.timing_model, args.extra)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode:
            print(f"FAILED {r['rel']}:\n{p.stderr[-3000:]}", file=sys.stderr)
        else:
            print(f"  simulated {r['rel']}", file=sys.stderr)
        return p.returncode
    if todo:
        print(f"simulating {len(todo)} runs with {args.workers} workers...", file=sys.stderr)
        with ThreadPoolExecutor(args.workers) as ex:
            rc = list(ex.map(go, todo))
        if any(rc):
            sys.exit(1)

    out = {"real_dir": args.real, "sim_dir": args.sim, "timing_model": args.timing_model, "runs": []}
    for r in runs:
        r["sim"] = json.load(open(os.path.join(r["sim_dir"], "replay", "summary.json")))
        check_workload(r["real"], r["sim"])
        if r["sim"]["simulated"]["policy"] != r["policy"]:
            raise ValueError(f"{r['rel']}: simulated policy mismatch")
        row = {"rel": r["rel"], "source": r["real"]["args"]["source"], "policy": r["policy"], "conc": r["conc"],
               "seed": r["real"]["args"]["seed"],
               "real_wall_s": r["real"]["wall_time"], "sim_cpu_s": r["sim"]["simulated"]["sim_seconds"],
               "real": {}, "sim": {}}
        per = {}
        for side, d in (("real", r["real_dir"]), ("sim", r["sim_dir"])):
            reqs, m = req_metrics(os.path.join(d, "replay", "requests.jsonl"))
            m["pins"] = pins(d, r[side])
            for k, _, get in METRICS:
                row[side][k] = get(r[side], m)
            per[side] = reqs
            sess = [json.loads(l) for l in open(os.path.join(d, "replay", "sessions.jsonl"))]
            per[side + "_sess"] = {s["job_id"]: s for s in sess}
        # per-session and per-request pairs (same job_id / turn on both sides)
        rs, ss = per["real_sess"], per["sim_sess"]
        row["sessions"] = [[rs[j]["jct"], ss[j]["jct"], rs[j]["service_time"], ss[j]["service_time"]]
                           for j in rs if j in ss and rs[j]["turns"] == ss[j]["turns"]]
        sim_req = {(q["job_id"], q["turn"]): q for q in per["sim"]}
        pairs = [(q, sim_req[(q["job_id"], q["turn"])]) for q in per["real"] if (q["job_id"], q["turn"]) in sim_req]
        row["requests"] = {
            "n": len(pairs),
            "cached_exact": sum(a["cached_tokens"] == b["cached_tokens"] for a, b in pairs) / len(pairs),
            "cached_r": pearson([a["cached_tokens"] for a, _ in pairs], [b["cached_tokens"] for _, b in pairs]),
            "e2e_r": pearson([a["e2e"] for a, _ in pairs], [b["e2e"] for _, b in pairs]),
            "ttft_r": pearson([a["ttft"] or 0 for a, _ in pairs], [b["ttft"] or 0 for _, b in pairs]),
            "full_hit_real": sum(a["cached_tokens"] >= a["ideal_cached_tokens"] for a, _ in pairs) / len(pairs),
            "full_hit_sim": sum(b["cached_tokens"] >= b["ideal_cached_tokens"] for _, b in pairs) / len(pairs),
        }
        out["runs"].append(row)

    # policy effects: each policy vs LRU on the same (source, concurrency, seed)
    base = {(r["source"], r["conc"], r["seed"]): r for r in out["runs"] if r["policy"] == "baseline"}
    out["effects"] = []
    for r in out["runs"]:
        b = base.get((r["source"], r["conc"], r["seed"]))
        if r["policy"] == "baseline" or b is None:
            continue
        e = {"source": r["source"], "conc": r["conc"], "policy": r["policy"]}
        for k in ("jct_mean", "jct_p90", "service_mean", "ttft_p90"):
            e[k] = {side: r[side][k] / b[side][k] - 1 for side in ("real", "sim")}
        out["effects"].append(e)

    # summary statistics across runs
    out["agreement"] = {}
    for k, label, _ in METRICS:
        xs = [(r["real"][k], r["sim"][k]) for r in out["runs"] if r["real"][k] is not None and r["sim"][k] is not None]
        if len(xs) < 3:
            continue
        x, y = [a for a, _ in xs], [b for _, b in xs]
        err = [b / a - 1 for a, b in xs if a]
        if not err:
            continue
        out["agreement"][k] = {"label": label, "n": len(xs), "pearson": pearson(x, y), "spearman": spearman(x, y),
                               "mape": statistics.mean(abs(e) for e in err), "bias": statistics.mean(err),
                               "max_abs_err": max(abs(e) for e in err)}
    ej = [(e["jct_mean"]["real"], e["jct_mean"]["sim"]) for e in out["effects"]]
    # needs runs with an LRU baseline on the same (source, concurrency); r needs 3+ effects
    out["effect_agreement"] = {
        "n": len(ej), "pearson": pearson([a for a, _ in ej], [b for _, b in ej]) if len(ej) >= 3 else None,
        "sign_agree": sum((a > 0) == (b > 0) for a, b in ej),
        "mean_abs_diff_pp": 100 * statistics.mean(abs(a - b) for a, b in ej) if ej else None,
    }
    # does the simulator pick the same best policy per (source, concurrency)?
    best = []
    for src, conc, seed in sorted(base):
        grp = [r for r in out["runs"] if (r["source"], r["conc"], r["seed"]) == (src, conc, seed)]
        best.append({"source": src, "conc": conc, "seed": seed,
                     "order_real": [r["policy"] for r in sorted(grp, key=lambda r: r["real"]["jct_mean"])],
                     "order_sim": [r["policy"] for r in sorted(grp, key=lambda r: r["sim"]["jct_mean"])]})
    out["ranking"] = best
    sess = [s for r in out["runs"] for s in r["sessions"]]
    out["session_agreement"] = {"n": len(sess), "jct_pearson": pearson([s[0] for s in sess], [s[1] for s in sess]),
                                "service_pearson": pearson([s[2] for s in sess], [s[3] for s in sess]),
                                "jct_median_abs_err": statistics.median(abs(s[1] / s[0] - 1) for s in sess)}
    out["cost"] = {"real_wall_h": sum(r["real_wall_s"] for r in out["runs"]) / 3600,
                   "sim_cpu_min": sum(r["sim_cpu_s"] for r in out["runs"]) / 60}

    # ---- markdown ----
    print("| run | " + " | ".join(lbl for _, lbl, _ in METRICS[:9]) + " |")
    print("|---|" + "---|" * 9)
    for r in out["runs"]:
        cells = []
        for k, _, _ in METRICS[:9]:
            a, b = r["real"][k], r["sim"][k]
            fmt = ".3f" if k == "reuse_efficiency" else ".2f" if k in ("prefill_amplification", "ttft_p50", "ttft_p90") \
                else ".0f" if k == "preemptions" else ".1f"
            cells.append(f"{format(a, fmt)} / {format(b, fmt)}" if a is not None and b is not None else "-")
        print(f"| {r['source']} c{r['conc']} {r['policy']} | " + " | ".join(cells) + " |")
    print("\n| metric | Pearson r | Spearman ρ | mean abs err | bias | max abs err |\n|---|---|---|---|---|---|")
    for k, a in out["agreement"].items():
        print(f"| {a['label']} | {a['pearson']:.3f} | {a['spearman']:.3f} | {a['mape']:.1%} | {a['bias']:+.1%} | {a['max_abs_err']:.1%} |")
    print("\n| config | policy | JCT vs LRU real | sim | p90 vs LRU real | sim |\n|---|---|---|---|---|---|")
    for e in out["effects"]:
        print(f"| {e['source']} c{e['conc']} | {e['policy']} | {e['jct_mean']['real']:+.1%} | {e['jct_mean']['sim']:+.1%} | "
              f"{e['jct_p90']['real']:+.1%} | {e['jct_p90']['sim']:+.1%} |")
    ea = out["effect_agreement"]
    if ea["n"]:
        r_txt = f"{ea['pearson']:.3f}" if ea["pearson"] is not None else "n/a (< 3 effects)"
        print(f"\npolicy effect (JCT vs LRU): r = {r_txt}, sign agrees {ea['sign_agree']}/{ea['n']}, "
              f"mean |real - sim| = {ea['mean_abs_diff_pp']:.1f} pp")
    for b in out["ranking"]:
        print(f"ranking {b['source']} c{b['conc']}: real {' < '.join(b['order_real'])} | sim {' < '.join(b['order_sim'])}")
    sa = out["session_agreement"]
    print(f"sessions: n={sa['n']}, JCT r = {sa['jct_pearson']:.3f}, service r = {sa['service_pearson']:.3f}, "
          f"median |err| = {sa['jct_median_abs_err']:.1%}")
    for r in out["runs"]:
        q = r["requests"]
        print(f"requests {r['rel']}: n={q['n']} cached-tokens exact {q['cached_exact']:.1%} r={q['cached_r']:.3f}; "
              f"full-reuse turns real {q['full_hit_real']:.1%} sim {q['full_hit_sim']:.1%}; e2e r={q['e2e_r']:.3f}")
    print(f"cost: real {out['cost']['real_wall_h']:.1f} h of GPU wall time vs sim {out['cost']['sim_cpu_min']:.1f} CPU-min")
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
