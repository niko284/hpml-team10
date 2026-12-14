"""Recheck the matched controls and each new round, retaining only audited measurements."""
import argparse
import csv
import json
from pathlib import Path

import matched as m
from audit_campaign import audit, archive

RAW = m.hw.ROOT / "results/raw"


def export_measurements(index):
    """Copy measured fields for each audited run without pooling repetitions."""
    fields = ("sessions", "requests_ok", "requests_failed", "wall_time", "jct_mean",
              "jct_p50", "jct_p90", "jct_p99", "service_mean", "ttft_mean", "ttft_p90",
              "cache_hit_rate", "prefill_tokens_computed", "prefill_amplification")
    rows = []
    for key, entry in sorted(index.items()):
        summary = m.read(m.hw.ROOT / entry["summary"])
        rows.append([*key.split("/"), entry["reused"], *(summary[k] for k in fields),
                     entry["pins"], summary["server_counters_delta"]["num_preemptions"],
                     entry["summary"]])
    with (m.ROOT / "measurements.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["device", "policy", "repeat", "reused", *fields, "pins",
                         "num_preemptions", "summary"])
        writer.writerows(rows)


def collect(folder, target, policy, rep, original=False):
    if target not in m.TARGETS or policy not in m.POLICIES or rep not in (1, 2, 3):
        raise ValueError("unexpected matched measurement")
    row = m.read(folder / "origin.json")
    if not original:
        expected, cfg = m.measurement(target, policy, rep)
        if expected != row:
            raise ValueError("unexpected source or arguments")
    else:
        cfg = m.config(target, m.TAGS[policy])
        if row["summary_sha256"][:16] != folder.name:
            raise ValueError("wrong historical source")
    record = audit(folder, target, row["summary_sha256"], cfg)
    info = m.read(folder / "run_info.json")
    summary = m.read(folder / "replay/summary.json")
    if (record["missing_ttft"] or summary["kv_capacity_tokens"] != 50912
            or any(summary["args"][k] != v for k, v in cfg["args"].items() if k != "out")):
        raise ValueError(f"incompatible workload in {folder}")
    pins = m.verify_policy(folder, target, policy)
    digest = m.workload(folder)
    rel = folder.relative_to(RAW)
    if original:
        compact = m.hw.ROOT / "results/campaigns" / rel
    else:
        if m.read(folder / "validated.json") != dict(workload=digest, pins=pins):
            raise ValueError("worker audit mismatch")
        checks = folder.parents[1] / "checks"
        baseline = m.read(checks / "baseline/tokens.json")
        if len(baseline) != 6 or any(len(x) != 16 for x in baseline):
            raise ValueError("incomplete probe")
        for mode in {"baseline", "repeat", policy}:
            m.verify_policy(checks / mode, target, "baseline" if mode == "repeat" else mode, True)
            if m.read(checks / mode / "tokens.json") != baseline:
                raise ValueError("tokens differ")
        compact = m.ROOT / "runs" / rel
    return (dict(source=row["summary_sha256"], reused=original, pins=pins, workload=digest,
                 project=record["project"], engine=record["engine"], image=record["image"],
                 summary=(compact / "replay/summary.json").relative_to(m.hw.ROOT).as_posix(),
                 raw=info.get("storage_bucket", "gs://hpml-team10") + "/results/runs/" + rel.as_posix()),
            compact)


def register(index, target, policy, rep, folder, original=False):
    entry, compact = collect(folder, target, policy, rep, original)
    k = m.key(target, policy, rep)
    if k in index and index[k] != entry:
        raise ValueError(f"duplicate {k}")
    for old_key, old in index.items():
        if old["workload"] != entry["workload"]:
            raise ValueError("different request sequences")
        if old_key.startswith(target + "/") and old["image"] != entry["image"]:
            raise ValueError("inconsistent device image")
        if k != old_key and (old["source"] == entry["source"] or old["raw"] == entry["raw"]):
            raise ValueError("repeated source")
    archive(folder, compact)
    index[k] = entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", nargs="*", help="downloaded campaign names in results/raw")
    args = p.parse_args()
    dst = m.ROOT / "index.json"
    index = m.read(dst) if dst.is_file() else {}
    for rep in (1, 2, 3):
        for folder in sorted((RAW / "unidab71a/v5e" / f"v5e_noise_r{rep}").glob("*")):
            tag = m.read(folder / "replay/summary.json")["args"]["tag"]
            policy = next(k for k, v in m.TAGS.items() if v == tag)
            register(index, "v5e", policy, rep, folder, True)
    register(index, "l4", "cost", 1, RAW / "ivaffab/l4/l4_cost_tracelab/d8c0797f69f7fdee", True)
    for name in args.prefix:
        folder = RAW / name
        worker = m.read(folder / "worker.json")
        markers = list(folder.glob("*/r*/validated.json"))
        if not markers:
            raise ValueError(f"no validated jobs in {folder}")
        for marker in markers:
            register(index, worker["target"], marker.parents[1].name, int(marker.parent.name[1:]), marker.parent)
    dst.parent.mkdir(exist_ok=True, parents=True)
    with dst.with_suffix(".csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["device", "policy", "repeat", "status", "summary", "raw"])
        for target in m.TARGETS:
            for policy in m.POLICIES:
                for rep in (1, 2, 3):
                    a = index.get(m.key(target, policy, rep), {})
                    status = ("reused" if a["reused"] else "verified") if a else "outstanding"
                    w.writerow([target, policy, rep, status, a.get("summary", ""), a.get("raw", "")])
    dst.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", newline="\n")
    export_measurements(index)
    print(len(index), "of", len(m.TARGETS) * len(m.POLICIES) * 3, "audited")


if __name__ == "__main__":
    main()
