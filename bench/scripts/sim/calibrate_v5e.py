"""Fit the 32k v5e model on two seed-1 runs and check six held-out seed-0 runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from timing import tpu_padding_spec

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], cwd=BENCH, check=True)


def load(path):
    return json.loads(path.read_bytes())


def check_inputs(root):
    expected = {
        "tpu_calib": {("swebench", "baseline_c5_s1"), ("gaia", "continuum_c10_s1")},
        "tpu_val": {(source, f"{policy}_c{c}_s0") for source, c in (("swebench", 5), ("gaia", 10))
                    for policy in ("baseline", "continuum", "always_hold")},
    }
    engines, images, ids = set(), set(), []
    for group, required in expected.items():
        for folder in sorted((root / group).glob("*")):
            marker = load(folder / "complete.json")
            info = load(folder / "run_info.json")
            flags = info["serve_args"]
            result = load(folder / "replay/summary.json")
            args = result["args"]
            engines.add(info["vllm_fork_commit"])
            images.add(info["base_image_digest"])
            if (info["accelerator"] != "v5litepod-1" or "--no-async-scheduling" not in flags
                    or flags[flags.index("--max-num-seqs") + 1] != "64"
                    or flags[flags.index("--max-num-batched-tokens") + 1] != "2048"
                    or args["block_size"] != 16 or args["max_context"] != 32768
                    or args["seed"] != int(group == "tpu_calib")
                    or marker["validated_requests"] != result["requests_ok"] or result["requests_failed"]
                    or folder.name != marker["source"][:16]):
                raise ValueError(f"unexpected run in {folder}")
            required.remove((args["source"], args["tag"]))
            ids.append(marker["source"])
        if required:
            raise ValueError(f"missing {group}: {required}")
    if len(engines) != 1 or len(images) != 1 or len(set(ids)) != 8:
        raise ValueError("inconsistent engine, image or run IDs")
    return dict(engine=engines.pop(), image=images.pop(), sources=ids)


def tables(out):
    timing = out / "timing_tpu_v5e.json"
    variant = load(timing)
    # Reproduce the team's _noS table recipe (16-token spacing and raw request count).
    variant["padding"] = dict(tpu_padding_spec(2048, 64, 16), pad_requests=False)
    alternate = out / "timing_tpu_v5e_nopad.json"
    alternate.write_text(json.dumps(variant, indent=1))
    for suffix, model, limit in (("", timing, 64), ("_b256", timing, 256), ("_nopad", alternate, 64)):
        run("cost_table.py", "--timing-model", model, "--b-max", limit,
            "--out", out / f"cost_table_tpu_v5e{suffix}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="downloaded campaign's v5e directory")
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    evidence = check_inputs(root)
    out.mkdir(parents=True, exist_ok=False)
    timing = out / "timing_tpu_v5e.json"
    run("fit_timing.py", *sorted((root / "tpu_calib").glob("*")), "--padding", "tpu",
        "--block-size", 16, "--max-num-seqs", 64, "--out", timing)
    run("validate.py", "--real", root / "tpu_val", "--sim", out / "validation",
        "--timing-model", timing, "--json", out / "validation.json", "--workers", 3,
        "--", "--model", args.model, "--trace", args.trace.resolve(),
        "--max-num-seqs", 64, "--kv-cache-dtype", "auto")
    tables(out)
    (out / "sources.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
