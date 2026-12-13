"""Wait for a global GPU slot in an explicitly selected project. Never create resources."""
import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time


def available(quotas):
    matches = [q for q in quotas if q["metric"] == "GPUS_ALL_REGIONS"]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous global GPU quota")
    return int(matches[0]["limit"]) - int(matches[0]["usage"])


def slots(project):
    cli = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    if not cli:
        raise FileNotFoundError("gcloud")
    result = subprocess.run(
        [cli, "compute", "project-info", "describe", "--project", project,
         "--format=json(quotas)", "--quiet"],
        capture_output=True, text=True, check=True, timeout=40)
    return available(json.loads(result.stdout)["quotas"])


def wait(projects, interval, timeout):
    deadline = time.monotonic() + timeout
    previous = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            pending = {p: pool.submit(slots, p) for p in projects}
            for project, query in pending.items():
                try:
                    count = query.result()
                except (subprocess.SubprocessError, KeyError, ValueError) as exc:
                    print(f"{project} quota unknown ({exc})", file=sys.stderr, flush=True)
                    continue
                if count != previous.get(project):
                    print(f"{project} {count} free", file=sys.stderr, flush=True)
                    previous[project] = count
                if count > 0:
                    return project
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(remaining, interval))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+")
    parser.add_argument("--interval", type=int, default=120, help="seconds between checks")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds, 0 for one check")
    args = parser.parse_args()
    if args.interval < 30 or args.timeout < 0:
        parser.error("minimum interval is 30 seconds and timeout cannot be negative")
    project = wait(args.projects, args.interval, args.timeout)
    if not project:
        sys.exit(1)
    print(project)
