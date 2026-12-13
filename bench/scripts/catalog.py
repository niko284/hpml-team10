"""Index only audited replays. Keep original source IDs for repetitions and substitutions."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
HARDWARE = RESULTS / "campaigns"


def load(path):
    return json.loads(path.read_bytes())


def rows():
    original = load(ROOT / "configs/original_runs.json")
    observed = {}
    for marker in sorted(HARDWARE.glob("*/*/*/*/complete.json")):
        folder = marker.parent
        info = load(folder / "run_info.json")
        meta = load(marker)
        data = load(folder / "replay/summary.json")
        source = meta["source"]
        if (source in observed or folder.name != source[:16] or data["requests_failed"]
                or load(folder / "origin.json")["summary_sha256"] != source
                or data["requests_ok"] != meta["validated_requests"]
                or data["manifest"]["trace"]["sha256_content"] != original[source]["trace_sha256"]):
            raise ValueError(f"invalid archive entry {folder}")
        observed[source] = dict(device=info["accelerator"], engine=info["vllm_fork_commit"],
                                project=info["hpml_team10_commit"], requests=data["requests_ok"],
                                summary=(folder / "replay/summary.json").relative_to(ROOT).as_posix(),
                                raw="gs://hpml-team10/results/runs/" + folder.relative_to(HARDWARE).as_posix())
    for marker in sorted((RESULTS / "simulations").glob("*/*/replay/validated_input.txt")):
        source = marker.read_text().strip()
        path = marker.with_name("summary.json")
        data = load(path)
        if (source in observed or data["requests_failed"] or data["requests_ok"] != original[source]["requests"]
                or data["manifest"]["trace"]["sha256_content"] != original[source]["trace_sha256"]):
            raise ValueError(f"invalid simulation {path}")
        observed[source] = dict(device=marker.parents[2].name, requests=data["requests_ok"],
                                summary=path.relative_to(ROOT).as_posix(),
                                project=data["manifest"]["project_git_commit"])
    with (ROOT / "docs/rerun_inventory.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] == "alias":
                continue
            key = row["summary_sha256"]
            yield dict(source=key, suite=row["suite"], execution=row["execution"],
                       original_device=original[key]["device"],
                       status="verified" if key in observed else "outstanding",
                       **observed.pop(key, {}))
    if observed:
        raise ValueError(f"unknown jobs: {list(observed)}")


if __name__ == "__main__":
    entries = list(rows())
    with (RESULTS / "rerun_status.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source", "suite", "execution", "original_device",
                                                    "status", "device", "project", "engine", "requests",
                                                    "summary", "raw"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    for kind in sorted({row["execution"] for row in entries}):
        group = [r for r in entries if r["execution"] == kind]
        print(kind, sum(r["status"] == "verified" for r in group), "/", len(group))
