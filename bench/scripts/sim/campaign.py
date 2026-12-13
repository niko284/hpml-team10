"""Run a disjoint subset of the original CPU sweep with the unified scheduler."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2]


def signature(key, cmd):
    digest = hashlib.sha256(json.dumps([key, cmd]).encode())
    for flag in ("--timing-model", "--cost-table"):
        if flag in cmd:
            digest.update(Path(cmd[cmd.index(flag) + 1]).read_bytes())
    for script in ("simulate.py", "timing.py", "engine.py", "../policies.py", "../replay.py"):
        digest.update((Path(__file__).parent / script).read_bytes())
    return digest.hexdigest()


def commands(opts):
    configs = json.loads((BENCH.parent / "configs/original_runs.json").read_bytes())
    original = "rtx5080" if opts.profile == "l4" else opts.profile
    keys = sorted(k for k, v in configs.items() if v["device"] == original
                  and "timing_model" in v["args"])
    for key in keys[opts.worker::opts.shards]:
        run = configs[key]
        a = run["args"].copy()
        trace = "codex" if a["source"] == "codex" else "sessions"
        a["trace"] = str(opts.traces / (trace + ".jsonl.gz"))
        a["model"] = opts.model
        a["out"] = str(opts.output / opts.profile / key[:16] / "replay")
        if a["policy"] == "cost_release" and not a.get("prefill_tps"):
            a["prefill_tps"] = 5800  # original RTX 5080 default
        for option in ("timing_model", "cost_table"):
            if a.get(option):
                filename = Path(a[option]).name
                if opts.profile == "l4":
                    filename = filename.replace("rtx5080", "l4")
                a[option] = str(opts.calibration / filename)
        if opts.execute and opts.profile == "tpu_v5e":
            timing = json.loads(Path(a["timing_model"]).read_bytes())
            padding = timing["padding"]
            if (padding["kind"] != "tpu" or timing["meta"]["block_size"] != a["block_size"]
                    or padding["max_num_batched_tokens"] != a["max_num_batched_tokens"]):
                raise ValueError("incompatible TPU calibration")
            a["max_num_seqs"] = padding["max_num_seqs"]
        cmd = [sys.executable, str(Path(__file__).with_name("simulate.py")), "--quiet"]
        for name, value in a.items():
            if name == "warmup":
                if not value:
                    cmd.append("--no-warmup")
            elif value is not None:
                cmd.extend(["--" + name.replace("_", "-"), str(value)])
        yield key, run, Path(a["out"]), cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=["tpu_v5e", "rtx5080", "l4", "a100"])
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip matching validated outputs")
    opts = p.parse_args()
    if not 0 <= opts.worker < opts.shards:
        p.error("invalid worker")
    for name in ("traces", "calibration", "output"):
        setattr(opts, name, getattr(opts, name).resolve())
    jobs = list(commands(opts))
    print(f"{opts.profile} worker {opts.worker} has {len(jobs)} jobs", flush=True)
    if not opts.execute:
        return
    remaining = []
    for key, run, out, cmd in jobs:
        marker = out / "validated_input.txt"
        stamp = out / "configuration.sha256"
        if (opts.resume and marker.is_file() and marker.read_text().strip() == key
                and stamp.read_text().strip() == signature(key, cmd)
                and (out / "summary.json").is_file()):
            continue
        if out.exists():
            raise FileExistsError(out)
        for option in ("--timing-model", "--cost-table", "--trace"):
            if option in cmd:
                path = Path(cmd[cmd.index(option) + 1])
                if not path.is_file():
                    raise FileNotFoundError(path)
        remaining.append((key, run, out, cmd))
    for key, run, out, cmd in remaining:
        out.mkdir(parents=True)
        subprocess.run(cmd, check=True, cwd=BENCH, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        result = json.loads((out / "summary.json").read_bytes())
        if (result["sessions"] != run["sessions"] or result["requests_failed"]
                or result["requests_ok"] != run["requests"]
                or result["manifest"]["trace"]["sha256_content"] != run["trace_sha256"]):
            raise ValueError(f"workload mismatch for {key}")
        (out / "configuration.sha256").write_text(signature(key, cmd) + "\n")
        (out / "validated_input.txt").write_text(key + "\n")


if __name__ == "__main__":
    main()
