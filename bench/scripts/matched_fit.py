"""Audit independent synchronous 16K measurements and derive B=0..16 reload costs."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import matched as m
from audit_campaign import audit, archive


def capture_sizes(log):
    choices = {tuple(json.loads(row)) for row in re.findall(
        r"""["']cudagraph_capture_sizes["']:\s*(\[[0-9, ]+\])""", log)}
    if len(choices) != 1:
        raise ValueError("missing or inconsistent CUDA graph capture sizes")
    return choices.pop()


def validate_table(table):
    if (table["L"] != list(range(128, 16385, 128)) or table["B"] != list(range(17))
            or table["meta"]["max_num_batched_tokens"] != 2048
            or table["meta"]["units"] != "seconds" or len(table["cost"]) != 128
            or any(len(row) != 17 or any(not math.isfinite(v) or v <= 0 for v in row)
                   for row in table["cost"])):
        raise ValueError("invalid reload estimates")


def session_ids(folder):
    return {json.loads(s)["job_id"].rsplit("#", 1)[0]
            for s in (folder / "replay/sessions.jsonl").read_bytes().splitlines()}


def fit(target, folder):
    out = m.ROOT / "calibration" / target
    runs, proofs, shapes = [], [], set()
    seen = session_ids(m.hw.ROOT / "results/raw/unidab71a/v5e/v5e_noise_r1/c0be958986eaabf1")
    for seed in m.CAL:
        tag = f"fit_s{seed}"
        path = folder / tag
        row, cfg = m.job(target, tag, seed)
        proof = audit(path, target, row["summary_sha256"], cfg)
        m.verify_run(path, target, True)
        measured = m.read(path / "replay/summary.json")
        if (proof["missing_ttft"] or measured["kv_capacity_tokens"] != 50912
                or any(measured["args"][key] != v for key, v in cfg["args"].items() if key != "out")):
            raise ValueError(f"unexpected calibration workload {tag}")
        ids = session_ids(path)
        if len(ids) != cfg["sessions"] or ids & seen:
            raise ValueError("calibration overlap")
        seen.update(ids)
        steps = path / "engine_steps.jsonl"
        n = 0
        with steps.open() as log:
            for line in log:
                event = json.loads(line)
                if "add" not in event:
                    if not event["t0"] <= event["ts"] <= event["tx"] <= event["tu"]:
                        raise ValueError("nonmonotonic step")
                    n += 1
        if n == 0:
            raise ValueError("no steps")
        if target == "l4":
            shapes.add(capture_sizes((path / "server.log").read_text(encoding="utf8", errors="replace")))
        proof.update(path=f"{folder.name}/{tag}", steps=n, sha256=m.sha(steps))
        proofs.append(proof)
        runs.append(path)
    if len({(p["image"], p["project"]) for p in proofs}) != 1 or len(shapes) > 1:
        raise ValueError("inconsistent calibration inputs")
    pad = ["--padding", "tpu"] if target in m.hw.TPUS else ["--capture-sizes", *map(str, shapes.pop())]
    sim = m.hw.BENCH / "scripts/sim"
    timing, table = out / "timing.json", out / "cost.json"
    out.mkdir(exist_ok=False, parents=True)
    m.hw.run([sys.executable, str(sim / "fit_timing.py"), *map(str, runs), *pad,
              "--block-size", "32", "--out", str(timing)])
    m.hw.run([sys.executable, str(sim / "cost_table.py"), "--timing-model", str(timing),
              "--out", str(table), "--max-len", "16384", "--b-max", "16"])
    data = m.read(table)
    validate_table(data)
    for path in runs:
        archive(path, out / path.name)
    record = dict(target=target, sources=proofs, sha256=m.sha(table), timing_sha256=m.sha(timing),
                  prefill_tps=4096 / data["cost"][data["L"].index(4096)][0], kappa=2)
    (out / "verified.json").write_text(json.dumps(record, indent=2), newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=m.TARGETS)
    parser.add_argument("folder", type=Path)
    opts = parser.parse_args()
    fit(opts.target, opts.folder)
