"""Render the static, offline-capable dashboard from verified aggregates."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "dashboard"


def render():
    data = []
    for src, cols in [
        ("hardware_means", "device policy mean_jct_s sd_jct_s gain_vs_lru_pct gain_vs_ttl_pct running_at_return mean_kv_demand_ratio total_preemptions mean_of_p90_s cache_hit_pct sessions_per_hour"),
        ("scaling_means", "device policy JCT_s sd_s vs_lru gain_vs_TTL_pct return_B pressure_mean preemptions series source agents kv_tokens"),
    ]:
        with (OUT / (src + ".csv")).open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                data.append([
                    row[key] if key in ("device", "policy", "source", "series")
                    else round(float(row[key]), 5) for key in cols.split()
                ])
    if len(data) != 32 + 1320:
        raise ValueError("Incomplete policy aggregates")
    html = (HERE / "dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (OUT / "index.html").write_text(
        html.replace("/*DATA*/", payload), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    render()
