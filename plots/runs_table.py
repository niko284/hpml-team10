"""One row per run for the shared results sheet, and a per-cell summary across repetitions.

    python plots/runs_table.py [RESULTS_DIR] [--csv runs.csv]     # default: results/

Rows: step, chip, policy, agents, gap type, run number, mean / p50 / p90 / p99 JCT, mean TTFT, hit rate,
prefill amplification, preemptions, pins, mean hold time, plus the run folder and serve command.
Sweep names map to steps:
  pilot*, l4_pilot*             exp1  (recorded gaps, run 0)
  <dev>_cost_trace / _tracelab  exp2  (A / B, run 0)
  <dev>_noise_r<k>              step1 (B, run k)
  <dev>_final_r<k>_<A|B>        step2-3 (run k)
The summary (markdown, stdout) pairs each run with LRU from the same sweep and repetition:
delta = (policy - LRU) / LRU in % of mean JCT (experiment 2's recorded-gap runs use experiment 1's LRU; step 2-3 sweeps without an LRU use the
noise run's LRU with the same repetition number), shown as mean and min..max over repetitions.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from sanity_check import timeline  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = args[0] if args else os.path.join(os.path.dirname(__file__), "..", "results")
CSV = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None


def classify(sweep):
    """(step, chip, gap type, run number) from a sweep name, or None."""
    m = re.fullmatch(r"(v5e|l4)_final_r(\d+)_([AB])", sweep)
    if m:
        return "step2-3", m[1], m[3], int(m[2])
    m = re.fullmatch(r"(v5e|l4)_noise_r(\d+)", sweep)
    if m:
        return "step1", m[1], "B", int(m[2])
    m = re.fullmatch(r"(v5e|l4)_cost_(trace|tracelab)", sweep)
    if m:
        return "exp2", m[1], "A" if m[2] == "trace" else "B", 0
    m = re.fullmatch(r"(l4_)?pilot(_load)?", sweep)
    if m:
        return "exp1", "l4" if m[1] else "v5e", "A", 0
    return None


def load(root):
    rows = []
    for summ in sorted(glob.glob(os.path.join(root, "runs", "*", "*", "replay", "summary.json"))):
        d = os.path.dirname(os.path.dirname(summ))
        sweep, run = d.replace(os.sep, "/").split("/")[-2:]
        cls = classify(sweep)
        m = re.fullmatch(r"(.+)_c(\d+)", run)
        if not cls or not m:
            continue
        s = json.load(open(summ))
        tl = timeline(os.path.join(d, "scheduler_timestamps")) or {}
        try:
            serve = " ".join(json.load(open(os.path.join(d, "run_info.json")))["serve_args"])
        except (OSError, ValueError, KeyError):
            serve = ""
        holds = tl.get("holds") or []
        rows.append({
            "step": cls[0], "chip": cls[1], "policy": "LRU" if m[1] == "baseline" else m[1],
            "agents": int(m[2]), "gaps": cls[2], "run": cls[3],
            "jct_mean": s["jct_mean"], "jct_p50": s.get("jct_p50"), "jct_p90": s.get("jct_p90"),
            "jct_p99": s.get("jct_p99"), "ttft_mean": s.get("ttft_mean"),
            "hit_rate": s.get("cache_hit_rate"), "prefill_amp": s.get("prefill_amplification"),
            "preemptions": (s.get("server_counters_delta") or {}).get("num_preemptions"),
            "pins": tl.get("pins"), "mean_hold_s": statistics.mean(holds) if holds else None,
            "requests_failed": s.get("requests_failed"),
            "folder": f"{sweep}/{run}", "serve_args": serve,
        })
    return rows


def summary(rows):
    lru = {(r["folder"].split("/")[0], r["agents"]): r for r in rows if r["policy"] == "LRU"}
    # Experiment 2's recorded-gap runs reused experiment 1's LRU (same chip, agents, gaps).
    lru_exp1 = {(r["chip"], r["agents"]): r for r in rows
                if r["policy"] == "LRU" and r["step"] == "exp1"}
    # The trimmed v5e plan reuses the noise runs' LRU (same cell; same repetition number).
    lru_noise = {(r["chip"], r["gaps"], r["agents"], r["run"]): r for r in rows
                 if r["policy"] == "LRU" and r["step"] == "step1"}
    cells = {}
    for r in rows:
        base = lru.get((r["folder"].split("/")[0], r["agents"]))
        if base is None and r["step"] == "exp2" and r["gaps"] == "A":
            base = lru_exp1.get((r["chip"], r["agents"]))
        if base is None and r["step"] == "step2-3":
            base = lru_noise.get((r["chip"], r["gaps"], r["agents"], r["run"]))
        delta = 100 * (r["jct_mean"] - base["jct_mean"]) / base["jct_mean"] if base else None
        key = (r["step"] if r["step"] != "step1" else "step2-3", r["chip"], r["gaps"], r["agents"],
               r["policy"])
        cells.setdefault(key, []).append((r, delta))
    print("| step | chip | gaps | agents | policy | n | delta JCT vs LRU % (mean, min..max) | "
          "JCT mean (s) | p99 (s) | preempt. | hit rate | pins |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else None

    for key in sorted(cells, key=lambda k: (k[0], k[1], k[2], k[3], k[4] != "LRU", k[4])):
        rs = cells[key]
        ds = [d for _, d in rs if d is not None]
        dtxt = f"{statistics.mean(ds):+.1f} ({min(ds):+.1f}..{max(ds):+.1f})" if ds else ""
        vals = [avg(r[f] for r, _ in rs) for f in ("jct_mean", "jct_p99", "preemptions", "hit_rate", "pins")]
        fmt = ["{:.1f}", "{:.1f}", "{:.1f}", "{:.1%}", "{:.0f}"]
        print("| " + " | ".join([*map(str, key[:4]), key[4], str(len(rs)), dtxt] +
                                ["" if v is None else f.format(v) for v, f in zip(vals, fmt)]) + " |")


if __name__ == "__main__":
    rows = load(ROOT)
    if CSV:
        with open(CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} runs -> {CSV}", file=sys.stderr)
    summary(rows)
