"""Publish aggregate-only progress for a scaling.py experiment to SHOW."""
import csv
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(os.environ["OUT"])
SHOW = Path(os.environ["SHOW"])
PHASES = ["16-agent references", "16-agent comparisons", "24-agent comparisons",
          "fixed and proportional", "other cache controls", "policy ablations", "extended grid"]


def load(path):
    return json.loads(path.read_bytes())


def publish(name, rows):
    if not rows:
        return
    tmp = SHOW / (name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        tmp.replace(SHOW / name)
    except PermissionError:
        print("Close the spreadsheet to update", name, flush=True)


def pair(rows):
    refs = {}
    keys = ("series", "device", "source", "n", "agents", "kv_tokens", "seed", "workload")
    for r in rows:
        if r["policy"] == "cost":
            refs[tuple(r[k] for k in keys)] = r["jct_mean"]
    for r in rows:
        ref = refs.get(tuple(r[k] for k in keys))
        r["gain_pct_vs_cost"] = 100 * (1 - r["jct_mean"] / ref) if ref else ""


def aggregate(rows):
    keys = ("series", "device", "source", "n", "agents", "kv_tokens", "policy")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for k, vals in sorted(groups.items()):
        if {r["seed"] for r in vals} != {0, 2, 3} or any(r["gain_pct_vs_cost"] == "" for r in vals):
            continue
        row = dict(zip(keys, k))
        for stat in ("jct_mean", "jct_p90", "gain_pct_vs_cost", "pressure_mean", "return_B",
                     "decode_B", "kv_usage", "queued", "full_fraction", "sessions_per_s",
                     "cache_hit_rate", "prefill_tokens_computed", "preemptions"):
            nums = [v[stat] for v in vals]
            row[stat] = statistics.mean(nums)
            row[stat + "_sd"] = statistics.stdev(nums)
        result.append(row)
    return result


def main():
    SHOW.mkdir(exist_ok=True)
    plan = load(OUT / "plan.json")
    totals = Counter(x["phase"] for x in plan.values())
    publish("simulation_plan.csv", [dict(key=k, **v, kv_tokens=v["blocks"] * 32) for k, v in plan.items()])
    publish("workloads.csv", [{k: v for k, v in x.items() if k != "ids"}
                              for x in load(OUT / "inputs.json").values()])
    cache = {}
    previous = -1
    while True:
        for p in (OUT / "ok").glob("*.json"):
            if p.stem not in cache:
                r = load(p)
                assert all(r[k] == v for k, v in plan[p.stem].items())
                cache[p.stem] = r
        if len(cache) != previous:
            rows = [cache[k] for k in plan if k in cache]
            pair(rows)
            publish("validated_simulations.csv", rows)
            publish("three_seed_results.csv", aggregate(rows))
            previous = len(cache)
        counts = Counter(v["phase"] for v in cache.values())
        busy = sorted(p.stem for p in (OUT / "busy").glob("*.json") if p.stem not in cache)
        failures = sorted(p.stem for p in (OUT / "failed").glob("*.json"))
        lines = ["HPML   |   32K scaling   |   CPU simulations only", time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                 f"{len(cache):,} / {len(plan):,} validated   |   {len(busy)} running   |   {len(failures)} failed", ""]
        lines += [f"{counts[i]:4} / {totals[i]:4}   {label}" for i, label in enumerate(PHASES)]
        lines += ["", "Active"] + busy + (["", "Failed"] + failures if failures else [])
        lines += ["", "Simulated estimates. Long contexts and larger batches require hardware validation.",
                  "A run enters the results only after request, token, cache, workload and cleanup checks pass."]
        pending = SHOW / "progress.tmp"
        pending.write_text("\n".join(lines) + "\n")
        pending.replace(SHOW / "progress.txt")
        if len(cache) == len(plan) or ((failures or (OUT / "STOP").exists()) and not busy):
            return
        time.sleep(12)


if __name__ == "__main__":
    main()
