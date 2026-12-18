"""Build local A100 input bundle. Keep the zip private. The traces are not pushed to Git."""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

BASE = "7b77ed581d92fa14e34ab43344837bb1ca1b4257"
ENGINE = "3f1bb0be1df12b821f086cd89e34bddd1382301a"
STEP = "30b1a9482394dc501de5b3703d1e85074e0d9238"
ROOT = Path(__file__).resolve().parents[1]
REV = "8d5221e44f5656616fc7351ae5b0e219434c100f"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def references():
    """Retain only the fields needed for comparison, omitting hosts and private paths."""
    rows = list(csv.DictReader((ROOT / "results/matched/index.csv").open()))
    rows += [
        r
        for r in csv.DictReader((ROOT / "results/rerun_status.csv").open())
        if r["execution"] == "hardware"
        and r["suite"] == "a100_codex_rec"
        and r["status"] == "verified"
    ]
    records = []
    for r in rows:
        path = ROOT / r["summary"]
        summary = json.loads(path.read_bytes())
        parent = path.parents[1]
        info = json.loads((parent / "run_info.json").read_bytes())
        args = summary["args"].copy()
        for k in ("out", "tag", "trace"):
            args.pop(k)
        cfg = parent / "continuum_meta.json"
        opts = json.loads(cfg.read_bytes())["config"] if cfg.is_file() else {}
        if info["vllm_fork_commit"] != ENGINE or info["vllm_base_commit"] != BASE:
            raise ValueError(f"Unexpected engine in {path}")
        manifest = summary["manifest"]
        if summary["requests_failed"]:
            raise ValueError(path)
        records.append(
            dict(
                device=r.get("device") if "policy" in r else "a100",
                policy=r.get("policy") or summary["args"]["tag"].split("_c27")[0],
                repeat=int(r.get("repeat", 1)),
                args=args,
                mean_jct_s=summary["jct_mean"],
                preemptions=summary["server_counters_delta"]["num_preemptions"],
                gpu=info["gpu"].split(",")[0] if info["gpu"] else None,
                policy_config=opts,
                batch_invariant=info.get("batch_invariant", False),
                trace=manifest["trace"]["sha256_content"],
                gap=manifest["gap_model"].get("sha256")
                if isinstance(manifest["gap_model"], dict)
                else None,
                requests=summary["requests_ok"],
                prompt=summary["prompt_tokens"],
                output=summary["server_counters_delta"]["generation_tokens"],
                kv=summary["kv_capacity_tokens"],
                server_args=info["serve_args"],
                source=r["summary"],
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    return records


def make(args):
    files = {}
    for name in ("a100.py", "setup.py", "constraints.txt", "a100_reference.py"):
        files[name] = (
            Path(__file__)
            .with_name(name)
            .read_bytes()
            .decode("utf-8-sig")
            .replace("\r\n", "\n")
            .encode()
        )
    for name in (
        "scripts/replay.py",
        "scripts/check_tokens.py",
        "scripts/profile_prefill.py",
        "scripts/matched.py",
        "scripts/matched_fit.py",
        "scripts/campaign.py",
        "scripts/sim/fit_timing.py",
        "scripts/sim/cost_table.py",
        "scripts/sim/timing.py",
        "scripts/audit_campaign.py",
        "scripts/policies.py",
        "data/tool_history/tracelab_cap60.json",
        "data/gap_models/tracelab_claude_v0.0.1.json",
        "docs/DATA.md",
    ):
        files["bench/" + name] = git(ROOT, "show", REV + ":bench/" + name)
    files[".team10-commit"] = (REV + "\n").encode()
    files["comparisons.json"] = json.dumps(references(), sort_keys=True).encode()
    sources = {}
    for row in (
        git(args.vllm, "ls-tree", "-r", ENGINE, "--", "vllm").decode().splitlines()
    ):
        meta, name = row.split("\t")
        if name.endswith(".py"):
            sources[name] = meta.split()[-1]
    files["engine_blobs.json"] = json.dumps(sources, sort_keys=True).encode()
    for fname in ("sessions", "codex"):
        data = Path(getattr(args, fname)).read_bytes()
        expected = (
            "facf97c7bc718cb4551af537507cca2d128069df8fe24f8116998f6068caf516"
            if fname == "sessions"
            else "279f943109ef4c0aeaf41b1b0fd43187fcaa48f1f04a62b1d30a3864d80178f6"
        )
        if hashlib.sha256(gzip.decompress(data)).hexdigest() != expected:
            raise ValueError(fname)
        files["traces/" + fname + ".jsonl.gz"] = data
    files["LICENSE-vllm"] = git(args.vllm, "show", ENGINE + ":LICENSE")
    for path in (
        git(args.vllm, "diff", "--name-only", BASE, ENGINE, "--", "vllm")
        .decode()
        .splitlines()
    ):
        if not path.endswith(".py"):
            raise ValueError(path)
        files["overlay/" + path] = git(args.vllm, "show", ENGINE + ":" + path)
    for mode, commit in [("measure", ENGINE), ("steps", STEP)]:
        files[mode + "/core.py"] = git(
            args.vllm, "show", commit + ":vllm/v1/engine/core.py"
        )
    for name in ("team10.patch", "step_log.patch"):
        files["patches/" + name] = git(ROOT, "show", REV + ":patches/" + name)
    table = json.loads(
        git(args.continuum, "show", "a7e4e8e:data/sim/cost_table_a100_b256.json")
    )
    table["cost"] = [[max(0.0, v) for v in r] for r in table["cost"]]
    files["codex_table.json"] = json.dumps(table).encode()
    idx = json.loads(git(ROOT, "show", REV + ":results/matched/index.json"))
    files["reference.json"] = json.dumps(
        dict(
            engine=ENGINE,
            step=STEP,
            base=BASE,
            project=REV,
            workload=idx["v5e/baseline/1"]["workload"],
            codex_table="continuum_gpu a7e4e8e b256, negatives clipped to zero",
        )
    ).encode()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            z.writestr(
                info,
                content,
                compress_type=zipfile.ZIP_STORED
                if name.endswith(".gz")
                else zipfile.ZIP_DEFLATED,
            )
    print(args.out, hashlib.sha256(Path(args.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sessions", "codex", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--vllm", default=ROOT.parent / "vllm")
    p.add_argument("--continuum", default=ROOT.parent / "continuum_gpu")
    make(p.parse_args())
