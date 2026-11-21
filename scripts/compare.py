"""Tabulate replay summaries under a sweep directory (runs/<sweep>/<policy>_c<N>/replay/summary.json)."""

import glob
import json
import os
import sys

root = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(root, "*", "replay", "summary.json"))):
    s = json.load(open(p))
    run = p.split(os.sep)[-3]
    policy, conc = run.rsplit("_c", 1)
    rows.append((int(conc), policy, s))
rows.sort(key=lambda r: (r[0], r[1]))

hdr = f"{'conc':>4} {'policy':<10} {'JCT mean':>9} {'JCT p90':>8} {'svc mean':>9} {'TTFT p90':>9} " \
      f"{'hit':>6} {'ideal':>6} {'reuse eff':>9} {'prefill amp':>11} {'preempt':>7} {'fail':>4}"
print(hdr); print("-" * len(hdr))
base = {}
for conc, policy, s in rows:
    if policy == "baseline":
        base[conc] = s
    rel = ""
    if policy != "baseline" and conc in base:
        rel = f"  JCT {s['jct_mean'] / base[conc]['jct_mean'] - 1:+.1%} vs baseline"
    pre = s["server_counters_delta"].get("num_preemptions")
    print(f"{conc:>4} {policy:<10} {s['jct_mean']:>9.2f} {s['jct_p90']:>8.2f} {s['service_mean']:>9.2f} "
          f"{s['ttft_p90']:>9.3f} {s['cache_hit_rate']:>6.1%} {s['ideal_cache_hit_rate']:>6.1%} "
          f"{s['reuse_efficiency']:>9.3f} {s['prefill_amplification']:>11.2f} {pre or 0:>7.0f} "
          f"{s['requests_failed']:>4}{rel}")
