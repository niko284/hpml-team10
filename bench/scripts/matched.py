"""Matched 16K TraceLab study. Never overwrite or re-label a historical source ID."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import campaign as hw

BASE = ["--max-model-len", "16384", "--block-size", "32", "--num-gpu-blocks-override", "1591"]
CAL = {1: (6, 232), 32: (16, 248)}
TARGETS = ("v5e", "l4")
POLICIES = ("baseline", "continuum", "cost", "always_hold", "bnow", "ema", "dist", "cost_release")
ROOT = hw.ROOT / "results" / "matched"
ENGINE = "3f1bb0be1df12b821f086cd89e34bddd1382301a"
STEP = "30b1a9482394dc501de5b3703d1e85074e0d9238"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(target, tag, seed=0):
    configs = read(hw.ROOT / "configs/original_runs.json")
    src = next(v for k, v in configs.items() if k.startswith("c0be958986eaabf1"))
    a = src["args"]
    a["tag"] = tag
    if seed:
        concurrency, count = CAL[seed]
        a.update(seed=seed, concurrency=concurrency, num_sessions=24, max_output=128, time_scale=0.05)
    else:
        count = 536
    return dict(args=a, requests=count, sessions=a["num_sessions"], trace_sha256=src["trace_sha256"],
                device=hw.DEVICES[target], serve_args=BASE)


def job(target, tag, seed=0, **details):
    cfg = config(target, tag, seed)
    row = dict(suite="matched_calib" if seed else "matched", target=target, tag=tag,
               settings=cfg, **details)
    row["summary_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return row, cfg


def claim(prefix, target):
    if not re.fullmatch("[a-z0-9][a-z0-9-]{1,50}", prefix):
        raise ValueError("invalid campaign name")
    if hw.ROOT != Path("/data/src/hpml-team10") or os.environ.get("ACCELERATOR") != hw.DEVICES[target]:
        raise ValueError("wrong VM")
    if target == "l4" and os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise ValueError("L4 batch-invariant mode required")
    folder = hw.RESULTS / prefix
    folder.mkdir(exist_ok=False)
    marker = folder / "worker.json"
    marker.write_text(json.dumps(dict(target=target, prefix=prefix)))
    hw.run(["gcloud", "storage", "cp", "--if-generation-match=0", str(marker),
            f"{hw.BUCKET}/results/runs/{prefix}/worker.json"])


def verify_run(folder, target, step=False):
    info = read(folder / "run_info.json")
    if (info["accelerator"] != hw.DEVICES[target] or not info["dev"]
            or info["vllm_fork_commit"] != (STEP if step else ENGINE)
            or info.get("batch_invariant", False) != (target == "l4")
            or info["serve_args"][8:14] != BASE
            or ("--no-async-scheduling" in info["serve_args"]) != step):
        raise ValueError(f"unexpected serving geometry in {folder}")
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    if f"async_scheduling={not step} max_num_batched_tokens=2048 max_num_seqs=256" not in log:
        raise ValueError(f"check effective scheduler settings in {folder}")


def calibrate(prefix, target):
    claim(prefix, target)
    flags = BASE + ["--no-async-scheduling"]
    probe = f"{prefix}/checks/base"
    ref = hw.preflight(probe, flags)
    verify_run(ref.parent, target, True)
    hw.preflight(f"{prefix}/checks/repeat", flags, ref)
    hw.upload(f"{prefix}/checks")
    for seed in CAL:
        tag = f"fit_s{seed}"
        row, cfg = job(target, tag, seed)
        hw.execute(f"{prefix}/{tag}", row, cfg, flags, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=TARGETS)
    p.add_argument("--calibrate", metavar="FRESH_PREFIX")
    opts = p.parse_args()
    if opts.calibrate:
        calibrate(opts.calibrate, opts.target)
    else:
        for seed in CAL:
            print(config(opts.target, f"fit_s{seed}", seed))


if __name__ == "__main__":
    main()
