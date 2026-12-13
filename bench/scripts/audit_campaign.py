"""Check local copies of completed campaign folders against their original inputs."""
import argparse
import json
import math
from pathlib import Path

from campaign import DEVICES, select


def read(path):
    return json.loads(path.read_bytes())


def audit(folder, target, source, cfg):
    marker = read(folder / "complete.json")
    info = read(folder / "run_info.json")
    replay = folder / "replay"
    summary = read(replay / "summary.json")
    requests = cfg.get("planned_requests", cfg["requests"])
    if (marker["source"] != source or read(folder / "origin.json")["summary_sha256"] != source
            or marker["validated_requests"] != requests or summary["requests_ok"] != requests
            or summary["requests_failed"] or summary["sessions"] != cfg["sessions"]
            or summary["manifest"]["trace"]["sha256_content"] != cfg["trace_sha256"]):
        raise ValueError("source or workload mismatch")
    if info["accelerator"] != DEVICES[target] or not info["dev"] or not info["vllm_fork_commit"]:
        raise ValueError("device or engine mismatch")
    turns = {}
    missing_ttft = 0
    with (replay / "requests.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            job = rec["job_id"]
            if ("error" in rec or rec["turn"] != turns.get(job, 0)
                    or not 0 <= rec["cached_tokens"] <= rec["prompt_tokens"]
                    or not math.isfinite(rec["e2e"]) or rec["e2e"] <= 0
                    or rec["output_tokens"] <= 0):
                raise ValueError(f"invalid request for {job}")
            if rec["ttft"] is None:
                missing_ttft += 1
            elif not 0 <= rec["ttft"] <= rec["e2e"]:
                raise ValueError(f"invalid first-token time for {job}")
            turns[job] = rec["turn"] + 1
    if sum(turns.values()) != requests or len(turns) != cfg["sessions"]:
        raise ValueError("request log truncated")
    with (replay / "sessions.jsonl").open() as stream:
        for line in stream:
            session = json.loads(line)
            if turns.pop(session["job_id"]) != session["turns"] or session["turns"] != session["planned_turns"]:
                raise ValueError("incomplete session")
    if turns:
        raise ValueError("session log truncated")
    return {"source": source, "requests": requests, "missing_ttft": missing_ttft,
            "engine": info["vllm_fork_commit"], "image": info["base_image_digest"],
            "project": info["hpml_team10_commit"], "path": str(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=DEVICES)
    parser.add_argument("roots", nargs="+", type=Path, help="one or more campaign directories")
    parser.add_argument("--suite", nargs="+")
    args = parser.parse_args()
    results, pending, errors = [], [], {}
    for _, row, cfg in select(args.target, args.suite, 1)[0]:
        source = row["summary_sha256"]
        rel = Path(args.target) / row["suite"] / source[:16]
        candidates = [root / rel for root in args.roots if (root / rel / "complete.json").is_file()]
        if not candidates:
            pending.append(source[:16])
        elif len(candidates) > 1:
            errors[source] = "duplicate completion"
        else:
            try:
                results.append(audit(candidates[0], args.target, source, cfg))
            except (OSError, KeyError, ValueError, TypeError) as exc:
                errors[source] = str(exc)
    print(json.dumps(dict(completed=results, pending=pending, errors=errors), indent=2))
    if errors or pending or not results:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
