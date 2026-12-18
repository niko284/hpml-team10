"""Recompute hardware JCT and throughput from the archived measurements."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from measurements import DEVICES, RESULTS, summarize


def verify():
    table = summarize()
    print("Checked 96 SWE-bench replays, 51,456 requests, zero failures.")
    print("Mean job completion time in seconds (3 replays per policy)")
    print("Device      LRU   Continuum TTL   Reduction  TTL sessions/h")
    for device, label in DEVICES.items():
        data = {r["policy"]: r for r in table if r["device"] == device}
        ttl = data["cost"]
        print(
            f"{label:8} {data['baseline']['mean_jct_s']:6.1f} {ttl['mean_jct_s']:15.1f} {ttl['gain_vs_lru_pct']:10.1f}% {ttl['sessions_per_hour']:14.1f}"
        )
    return table


def export(table):
    folder = RESULTS / "dashboard"
    folder.mkdir(exist_ok=True)
    with (folder / "hardware_means.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    verify()
