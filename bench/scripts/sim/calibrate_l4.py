"""Use measured L4 calibration and held-out replays for the former RTX workload grid."""
import argparse
import json
import re
from pathlib import Path

from calibrate_v5e import load, run


def capture_sizes(folder):
    pattern = re.compile(r"['\"]cudagraph_capture_sizes['\"]:\s*(\[[0-9, ]+\])")
    with (folder / "server.log").open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            match = pattern.search(line)
            if match:
                return tuple(json.loads(match[1]))
    raise ValueError(f"{folder}: missing CUDA graph sizes")


def check_inputs(root, *, allow_partial_validation=False):
    splits = {
        "calib": {("swebench", "baseline_c6_s1"), ("gaia", "continuum_c12_s1")},
        "exp1": {(source, f"{policy}_c{conc}_s0")
                 for source, loads in (("swebench", (5, 7)), ("gaia", (10, 14)))
                 for conc in loads for policy in ("baseline", "continuum", "always_hold")},
    }
    signatures, ids, missing = set(), [], []
    for group, wanted in splits.items():
        for folder in sorted((root / group).glob("*")):
            marker = load(folder / "complete.json")
            info = load(folder / "run_info.json")
            result = load(folder / "replay/summary.json")
            args, flags = result["args"], info["serve_args"]
            if (info["accelerator"] != "nvidia-l4" or "--no-async-scheduling" not in flags
                    or flags[flags.index("--max-num-seqs") + 1] != "256"
                    or flags[flags.index("--max-num-batched-tokens") + 1] != "2048"
                    or flags[flags.index("--kv-cache-dtype") + 1] != "fp8"
                    or args["block_size"] != 32 or args["max_context"] != 32768
                    or args["seed"] != int(group == "calib") or result["requests_failed"]
                    or marker["validated_requests"] != result["requests_ok"]
                    or folder.name != marker["source"][:16]):
                raise ValueError(f"unexpected run in {folder}")
            wanted.remove((args["source"], args["tag"]))
            ids.append(marker["source"])
            signatures.add((info["vllm_fork_commit"], info["base_image_digest"],
                            info.get("batch_invariant", False), capture_sizes(folder)))
        if wanted and group == "exp1" and allow_partial_validation and len(wanted) < 12:
            missing = sorted(wanted)
        elif wanted:
            raise ValueError(f"missing {group}: {wanted}")
    if len(signatures) != 1 or len(set(ids)) != 14 - len(missing):
        raise ValueError("inconsistent L4 calibration")
    engine, image, invariant, sizes = signatures.pop()
    return dict(device="nvidia-l4", engine=engine, image=image, batch_invariant=invariant,
                capture_sizes=sizes, sources=ids, held_out_count=12 - len(missing),
                missing_held_out=missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-partial-validation", action="store_true",
                        help="Require both calibration runs and validate the available held-out subset")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    evidence = check_inputs(root, allow_partial_validation=args.allow_partial_validation)
    if evidence["missing_held_out"]:
        print("Partial validation, missing", evidence["missing_held_out"], flush=True)
    out.mkdir(parents=True, exist_ok=False)
    timing = out / "timing_l4.json"
    run("fit_timing.py", *sorted((root / "calib").glob("*")), "--block-size", 32,
        "--capture-sizes", *evidence["capture_sizes"], "--out", timing)
    run("validate.py", "--real", root / "exp1", "--sim", out / "validation",
        "--timing-model", timing, "--json", out / "validation.json", "--workers", 3,
        "--", "--model", args.model, "--trace", args.trace.resolve())
    run("cost_table.py", "--timing-model", timing, "--out", out / "cost_table_l4.json")
    (out / "sources.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
