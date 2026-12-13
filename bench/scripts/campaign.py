"""Partition measured configurations and run a single worker on the matching VM."""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

from policies import configure_policy

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
RESULTS = Path("/data/results/runs")
DEVICES = {"v5e": "v5litepod-1", "l4": "nvidia-l4", "a100": "nvidia-tesla-a100"}


def select(target, suite, shards):
    configs = json.loads((ROOT / "configs/original_runs.json").read_bytes())
    with (ROOT / "docs/rerun_inventory.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    work = []
    for r in rows:
        if r["execution"] != "hardware" or r["status"] == "alias":
            continue
        c = configs[r["summary_sha256"]]
        if c["device"] != DEVICES[target] and not (target == "l4" and c["device"] == "rtx5080"):
            continue
        if suite and r["suite"] not in suite:
            continue
        work.append((float(r["hardware_replay_seconds"]), r, c))
    bins = [[] for _ in range(shards)]
    for item in sorted(work, key=lambda x: -x[0]):
        min(bins, key=lambda b: sum(x[0] for x in b)).append(item)
    return bins


def server_flags(r, cfg):
    flags = cfg["serve_args"]
    if not flags:
        if r["suite"] in ("pilot", "test_continuum"):
            # Reconstructed L4 equivalents of the November pilot in bench/RESULTS.md.
            args = ["--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
                    "--block-size", "16", "--num-gpu-blocks-override", "2243"]
            if r["suite"] == "test_continuum" or cfg["args"]["tag"].startswith("continuum"):
                args += ["--scheduling-policy", "continuum"]
            return args
        raise ValueError("missing historical server flags")
    if r["repo"] == "hpml-team10":
        if flags[:8] != ["--served-model-name", "Qwen3-4B", "--port", "8000",
                         "--enable-prefix-caching", "--enable-prompt-tokens-details",
                         "--generation-config", "vllm"]:
            raise ValueError("unexpected server defaults")
        return flags[8:]
    # Reconstruct equivalent options on the common port. Retain historical geometry.
    args = []
    for flag in ("--max-model-len", "--gpu-memory-utilization", "--kv-cache-dtype",
                 "--block-size", "--max-num-batched-tokens", "--max-num-seqs",
                 "--num-gpu-blocks-override"):
        if flag in flags:
            args.extend([flag, flags[flags.index(flag) + 1]])
    env = cfg["original_policy_settings"]
    policy = cfg["args"]["tag"].split("_c")[0]
    if policy == "replay":
        policy = "continuum" if "--scheduling-policy" in flags else "baseline"
    if "--block-size" not in args:
        args.extend(["--block-size", str(cfg["args"]["block_size"])])
    table = env.get("VLLM_CONTINUUM_COST_TABLE")
    kappa = env.get("VLLM_CONTINUUM_KAPPA")
    tps = env.get("VLLM_CONTINUUM_PREFILL_TPS")
    sched, extra = configure_policy(policy, kappa=float(kappa) if kappa else None,
                                    prefill_tps=float(tps) if tps else None,
                                    cost_table=Path("/data/profiles") / Path(table).name if table else None)
    if sched != "fcfs":
        args.extend(["--scheduling-policy", sched, "--additional-config", json.dumps(extra)])
    return args


def replay_flags(a):
    args = []
    for k in ("source", "num_sessions", "min_turns", "max_context", "max_output",
              "concurrency", "session_rate", "gap_seed", "gap_cap", "time_scale",
              "seed", "block_size", "tag", "settle"):
        if a.get(k) is not None:
            args.extend(["--" + k.replace("_", "-"), str(a[k])])
    if not a.get("warmup", True):
        args.append("--no-warmup")
    if a.get("gap_model", "trace") != "trace":
        args.extend(["--gap-model", a["gap_model"]])
    trace = "codex" if a["source"] == "codex" else "sessions"
    return args + ["--trace", f"/data/traces/qwen3/{trace}.jsonl.gz"]


def run(cmd):
    subprocess.run(cmd, check=True)


def execute(name, row, cfg, flags, target):
    out = RESULTS / name
    if out.exists():
        raise FileExistsError(out)
    if not cfg["trace_sha256"]:
        raise ValueError("missing validated campaign input hash")
    if Path("/data/src/hpml-team10") != ROOT:
        raise RuntimeError("execute on a provisioned VM")
    try:
        calibration = row["suite"].endswith("calib")
        mode = ["--steps"] if calibration else []
        run(["serve", "--dev", "--bg", *mode, "--run", name, "Qwen3-4B", *flags])
        meta = json.loads((out / "run_info.json").read_bytes())
        if meta["accelerator"] != DEVICES[target] or not meta["dev"]:
            raise RuntimeError("wrong device or image")
        if cfg["device"] != DEVICES[target]:
            notes = "L4 substitution for historical RTX 5080."
            if not cfg["serve_args"]:
                notes += " Pilot settings reconstructed from bench/RESULTS.md."
            row = {**row, "status": "changed-config", "device": DEVICES[target],
                   "notes": notes}
        (out / "origin.json").write_text(json.dumps(row, indent=2))
        run(["docker", "exec", "-w", str(BENCH), "vllm", "python3", "scripts/replay.py",
             "--out", str(out / "replay"), *replay_flags(cfg["args"])])
        summary = json.loads((out / "replay/summary.json").read_bytes())
        if (summary["requests_failed"] or summary["sessions"] != cfg["sessions"]
                or summary["requests_ok"] != cfg.get("planned_requests", cfg["requests"])
                or summary["manifest"]["trace"]["sha256_content"] != cfg["trace_sha256"]):
            raise RuntimeError("replay does not match the validated trace")
    finally:
        run(["serve", "stop"])
        if out.exists():
            run(["gcloud", "storage", "rsync", "--recursive", str(out),
                 "gs://hpml-team10/results/runs/" + name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=DEVICES)
    parser.add_argument("--suite", nargs="+")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--execute", metavar="FRESH_CAMPAIGN")
    opts = parser.parse_args()
    if not 0 <= opts.worker < opts.shards:
        parser.error("invalid worker")
    jobs = select(opts.target, opts.suite, opts.shards)[opts.worker]
    if not jobs:
        parser.error("empty worker")
    scheduled = []
    for seconds, row, cfg in jobs:
        key = row["summary_sha256"]
        name = f"{opts.execute}/{opts.target}/{row['suite']}/{key[:16]}"
        try:
            flags = server_flags(row, cfg)
        except ValueError as e:
            print("BLOCKED", key, e)
            continue
        print(row["suite"], key[:16], cfg["args"]["tag"], round(seconds))
        scheduled.append((name, row, cfg, flags))
    print(f"{len(scheduled)}/{len(jobs)} configured, historical replay {sum(x[0] for x in jobs)/3600:.2f} h")
    if len(jobs) != len(scheduled):
        sys.exit(1)
    if opts.execute:
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", opts.execute):
            parser.error("invalid campaign name")
        for item in scheduled:
            execute(*item, opts.target)


if __name__ == "__main__":
    main()
