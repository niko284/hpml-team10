"""Check trace identities and replay counts before provisioning a campaign."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import replay

ROOT = Path(__file__).resolve().parents[2]


def check(traces):
    runs = json.loads((ROOT / "configs/original_runs.json").read_bytes())
    with (ROOT / "docs/rerun_inventory.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    unique = [r["summary_sha256"] for r in rows if r["status"] != "alias"]
    if Counter(unique) != Counter(runs.keys()):
        raise ValueError("inventory and configuration IDs disagree")
    paths = {r["summary_path"]: r["summary_sha256"] for r in rows}
    for r in rows:
        if r["status"] == "alias" and paths[r["notes"]] != r["summary_sha256"]:
            raise ValueError(r)
    sha = {k: replay.sha256_file(str(v), decompress=True) for k, v in traces.items()}
    selections = {}
    matched = Counter()
    failures = []
    incomplete = {}
    for key, run in runs.items():
        a = run["args"]
        source = a["source"]
        name = "codex" if source == "codex" else "sessions"
        if run["trace_sha256"] and sha[name] != run["trace_sha256"]:
            raise ValueError(f"{key} has a different trace hash")
        selection = (source, a["max_context"], a["max_output"], a["min_turns"])
        if selection not in selections:
            sessions = replay.load_sessions(traces[name], *selection)
            selections[selection] = [(s["session_id"], len(s["turns"])) for s in sessions]
        counts = selections[selection].copy()
        random.Random(a["seed"]).shuffle(counts)
        counts = counts[:a["num_sessions"]]
        planned = sum(n for _, n in counts)
        if not counts or len(counts) != run["sessions"]:
            failures.append(key)
        elif run.get("historical_failures") and planned > run["requests"]:
            incomplete[key] = {"planned": planned, "historical_ok": run["requests"]}
        elif planned != run["requests"]:
            failures.append(key)
        else:
            matched["counts_only" if run.get("missing_historical_hash") else "counts_and_hash"] += 1
    print(json.dumps(dict(matched=matched, failures=failures, historical_incomplete=incomplete,
                          traces=sha), indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("sessions", "codex"):
        parser.add_argument("--" + name, type=Path, default=Path("/data/traces/qwen3") / (name + ".jsonl.gz"))
    check(vars(parser.parse_args()))
