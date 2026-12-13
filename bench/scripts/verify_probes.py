"""Validate token equality, measured cache hits and scheduler lifetimes in saved probes."""
import argparse
import hashlib
import json
from pathlib import Path


def check(group, mode):
    folder = group / mode
    info = json.loads((folder / "run_info.json").read_bytes())
    baseline = json.loads((group / "baseline/run_info.json").read_bytes())
    if info.get("batch_invariant", False) != baseline.get("batch_invariant", False):
        raise ValueError(f"{folder}: inconsistent batch invariance setting")
    for key in ("accelerator", "base_image_digest", "model", "vllm_fork_commit", "hpml_team10_commit"):
        if not info[key] or info[key] != baseline[key]:
            raise ValueError(f"{folder}: inconsistent {key}")
    tokens = json.loads((folder / "tokens.json").read_bytes())
    if len(tokens) != 6 or any(len(t) != 16 for t in tokens):
        raise ValueError(f"{folder}: incomplete output")
    if tokens != json.loads((group / "baseline/tokens.json").read_bytes()):
        raise ValueError(f"{folder}: generated token IDs differ")
    timeline = json.loads((folder / "scheduler_timestamps").read_bytes())
    if mode not in ("baseline", "repeat"):
        config = json.loads((folder / "continuum_meta.json").read_bytes())["config"]
        if config["ttl"] != mode:
            raise ValueError(f"{folder}: policy mismatch")
    pins = 0
    hits = []
    for i in range(3):
        events = timeline[f"check-{i}"]
        pair = [e["hit_length"] for e in events if "hit_length" in e]
        if len(pair) != 2 or pair[0] != 0 or pair[1] < 256:
            raise ValueError(f"{folder}: unexpected cache counters {pair}")
        hits.append(pair[1])
        starts = [e for e in events if "pinned_time" in e]
        ends = [e for e in events if "unpinned_time" in e]
        if mode in ("baseline", "repeat") and starts:
            raise ValueError(f"{folder}: baseline pinned cache blocks")
        if len(starts) != len(ends) or len(starts) > 1:
            raise ValueError(f"{folder}: unmatched pins")
        if starts and (starts[0]["ttl_rule"] != mode or
                       ends[0]["unpinned_time"] < starts[0]["pinned_time"]):
            raise ValueError(f"{folder}: invalid pin lifetime")
        if mode in ("always_hold", "cost_release", "static") and not starts:
            raise ValueError(f"{folder}: expected a pin")
        if mode == "cost" and not any(e.get("ttl_rule") == mode for e in events):
            raise ValueError(f"{folder}: no cost decision")
        pins += len(starts)
    return dict(accelerator=info["accelerator"], engine=info["vllm_fork_commit"],
                project=info["hpml_team10_commit"], image=info["base_image_digest"],
                policy=mode, batch_invariant=info.get("batch_invariant", False),
                requests=6, pins=pins, releases=pins, return_hits=hits,
                token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("policies", nargs="+")
    args = parser.parse_args()
    results = [check(args.folder, mode) for mode in ["baseline", *args.policies]]
    print(json.dumps({"folder": args.folder.name, "checks": results}, indent=2))
