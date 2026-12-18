"""Validate the four-device matched study without private traces or vLLM."""

import csv
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEVICES = {"l4": "L4", "a100": "A100", "v5e": "TPU v5e", "v6e": "TPU v6e"}
POLICIES = {
    "baseline": "LRU",
    "always_hold": "Always hold",
    "continuum": "Fixed 2 s",
    "cost": "Continuum TTL",
    "bnow": "Current B",
    "ema": "Moving average",
    "dist": "Distribution",
    "cost_release": "Lazy Release",
}
WORKLOAD = "fd658370d364b529c2d6b308404cb7e15eaeb083164e7478155da9dd80998fdd"


def rows(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(records):
    """A duplicate must not silently overwrite a repetition."""
    index = {}
    for r in records:
        k = (r["device"], r["policy"], r["repeat"])
        if k in index:
            raise ValueError(f"Duplicate replay {k}")
        index[k] = r
    return index


def check_study():
    runs = keyed(
        rows("matched/measurements.csv") + rows("matched/a100/measurements.csv")
    )
    checks = keyed(rows("studies/workload_check.csv"))
    running = keyed(rows("studies/running.csv"))
    keys = set(itertools.product(DEVICES, POLICIES, ("1", "2", "3")))
    if not (runs.keys() == checks.keys() == running.keys() == keys):
        raise ValueError("Expected exactly three replays of each policy on each device")
    if len({x["initial_send_order"] for x in checks.values()}) != 1:
        raise ValueError("Session order differs across replays")
    sources = {r["source"]: r for r in rows("studies/hardware.csv")}
    seen = set()
    for k, r in runs.items():
        ref = sources[r["summary"]]
        check = checks[k]
        # Colab's "sha256" identifies the containing ZIP, not the summary.
        digest = check["summary_sha256"]
        if digest in seen or digest != ref["summary_sha256"]:
            raise ValueError(f"Repeated or mismatched summary for {k}")
        seen.add(digest)
        if check["signature"] != WORKLOAD or check["requests"] != "536":
            raise ValueError(f"Workload mismatch for {k}")
        expected = {
            "device": k[0],
            "workload": "swebench",
            "agents": "16",
            "max_context": "16384",
            "kv_tokens": "50912",
            "sessions": "48",
            "requests_ok": "536",
            "requests_failed": "0",
        }
        if (
            any(ref[a] != b for a, b in expected.items())
            or r["sessions"] != "48"
            or r.get("requests_ok", r.get("requests")) != "536"
            or r.get("requests_failed", r.get("failed")) != "0"
        ):
            raise ValueError(f"Incomplete or incompatible replay {k}")
        for name in ("jct_mean", "jct_p90", "wall_time", "cache_hit_rate"):
            if not math.isclose(float(r[name]), float(ref[name]), rel_tol=1e-10):
                raise ValueError(f"Inconsistent {name} for {k}")
        if (
            not float(r["num_preemptions"])
            == float(ref["preemptions"])
            == float(running[k]["preemptions"])
        ):
            raise ValueError(f"Inconsistent preemption counts for {k}")
    return runs, running


def summarize():
    runs, running = check_study()
    result = []
    for d in DEVICES:

        def samples(p, field, data=runs, device=d):
            return [float(data[device, p, i][field]) for i in ("1", "2", "3")]

        lru = mean(samples("baseline", "jct_mean"))
        ttl = mean(samples("cost", "jct_mean"))
        for p in POLICIES:
            times = samples(p, "jct_mean")
            t = mean(times)
            result.append(
                {
                    "device": d,
                    "policy": p,
                    "tag": "baseline"
                    if p == "baseline"
                    else "reference"
                    if p == "cost"
                    else "variant",
                    "mean_jct_s": t,
                    "sd_jct_s": stdev(times),
                    "mean_of_p90_s": mean(samples(p, "jct_p90")),
                    "gain_vs_lru_pct": 100 * (1 - t / lru),
                    "gain_vs_ttl_pct": 100 * (1 - t / ttl),
                    "total_preemptions": int(sum(samples(p, "num_preemptions"))),
                    "cache_hit_pct": 100 * mean(samples(p, "cache_hit_rate")),
                    "mean_kv_demand_ratio": mean(
                        samples(p, "kv_demand_ratio", running)
                    ),
                    "running_at_return": mean(samples(p, "running_at_return", running)),
                    "sessions_per_hour": 48 * 3 * 3600 / sum(samples(p, "wall_time")),
                }
            )
    return result
