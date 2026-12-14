"""Matched 16K TraceLab study. Never overwrite or re-label a historical source ID."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import campaign as hw

BASE = ["--max-model-len", "16384", "--block-size", "32", "--num-gpu-blocks-override", "1591"]
CAL = {1: (6, 232), 32: (16, 248)}
ORIGINAL_TARGETS = ("v5e", "l4")
TARGETS = (*ORIGINAL_TARGETS, "v6e")
POLICIES = ("baseline", "continuum", "cost", "always_hold", "bnow", "ema", "dist", "cost_release")
ROOT = hw.ROOT / "results" / "matched"
ENGINE = "3f1bb0be1df12b821f086cd89e34bddd1382301a"
STEP = "30b1a9482394dc501de5b3703d1e85074e0d9238"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(target, tag, seed=0):
    configs = read(hw.ROOT / "configs/original_runs.json")
    src = next(v for k, v in configs.items() if k.startswith("c0be958986eaabf1"))
    a = src["args"]
    a["tag"] = tag
    if seed:
        concurrency, count = CAL[seed]
        a.update(seed=seed, concurrency=concurrency, num_sessions=24, max_output=128, time_scale=0.05)
    else:
        count = 536
    return dict(args=a, requests=count, sessions=a["num_sessions"], trace_sha256=src["trace_sha256"],
                device=hw.DEVICES[target], serve_args=BASE)


def job(target, tag, seed=0, **details):
    cfg = config(target, tag, seed)
    row = dict(suite="matched_calib" if seed else "matched", target=target, tag=tag,
               settings=cfg, **details)
    row["summary_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return row, cfg


def claim(prefix, target):
    if not re.fullmatch("[a-z0-9][a-z0-9-]{1,50}", prefix):
        raise ValueError("invalid campaign name")
    if hw.ROOT != Path("/data/src/hpml-team10") or os.environ.get("ACCELERATOR") != hw.DEVICES[target]:
        raise ValueError("wrong VM")
    if target == "l4" and os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise ValueError("L4 batch-invariant mode required")
    folder = hw.RESULTS / prefix
    folder.mkdir(parents=True, exist_ok=False)
    marker = folder / "worker.json"
    marker.write_text(json.dumps(dict(target=target, prefix=prefix)))
    hw.run(["gcloud", "storage", "cp", "--if-generation-match=0", str(marker),
            f"{hw.BUCKET}/results/runs/{prefix}/worker.json"])


def verify_run(folder, target, step=False):
    info = read(folder / "run_info.json")
    if (info["accelerator"] != hw.DEVICES[target] or not info["dev"]
            or info["vllm_fork_commit"] != (STEP if step else ENGINE)
            or info.get("batch_invariant", False) != (target == "l4")
            or info["serve_args"][8:14] != BASE
            or ("--no-async-scheduling" in info["serve_args"]) != step):
        raise ValueError(f"unexpected serving geometry in {folder}")
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    if f"async_scheduling={not step} max_num_batched_tokens=2048 max_num_seqs=256" not in log:
        raise ValueError(f"check effective scheduler settings in {folder}")


def calibrate(prefix, target):
    claim(prefix, target)
    flags = BASE + ["--no-async-scheduling"]
    probe = f"{prefix}/checks/base"
    ref = hw.preflight(probe, flags)
    verify_run(ref.parent, target, True)
    hw.preflight(f"{prefix}/checks/repeat", flags, ref)
    hw.upload(f"{prefix}/checks")
    for seed in CAL:
        tag = f"fit_s{seed}"
        row, cfg = job(target, tag, seed)
        hw.execute(f"{prefix}/{tag}", row, cfg, flags, target)


HISTORY = "/data/src/hpml-team10/bench/data/tool_history/tracelab_cap60.json"
TAGS = {"baseline": "baseline_c16", "continuum": "continuum_c16", "cost": "continuum-cost_c16"}


def settings(target, policy):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if policy == "baseline":
        return {}
    opts = dict(ttl="static" if policy == "continuum" else policy, history=HISTORY)
    if policy == "cost":
        opts.update(profile=f"/data/profiles/{hw.DEVICES[target]}.json")
    if policy in ("bnow", "ema", "dist", "cost_release"):
        directory = ROOT / "calibration" / target
        table = directory / "cost.json"
        meta = read(directory / "verified.json")
        if meta["target"] != target or meta["sha256"] != sha(table):
            raise ValueError("wrong device or changed calibration table")
        if policy == "cost_release":
            opts.update(kappa=meta["kappa"], prefill_tps=meta["prefill_tps"])
        else:
            opts.update(ttl="table", profile=f"/data/src/hpml-team10/results/matched/calibration/{target}/cost.json",
                        batch="now" if policy == "bnow" else policy, halflife=20)
    return opts


def flags_for(target, policy):
    opts = settings(target, policy)
    if not opts:
        return BASE.copy()
    return BASE + ["--scheduling-policy", "continuum", "--additional-config",
                   json.dumps({"continuum": opts}, separators=(",", ":"))]


def workload(folder):
    rows = []
    with (folder / "replay/requests.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append([r["job_id"].rsplit("#", 1)[0], r["turn"], r["prompt_tokens"],
                         r["output_tokens"], r["tool"], r["pre_gap"]])
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def verify_policy(folder, target, policy, probe=False):
    verify_run(folder, target)
    opts = settings(target, policy)
    args = read(folder / "run_info.json")["serve_args"][8:]
    if args != flags_for(target, policy):
        raise ValueError(f"incorrect settings {folder}")
    timeline = read(folder / "scheduler_timestamps")
    events = [e for j, history in timeline.items() if j != "warmup" for e in history]
    pins = sum("pinned_time" in e for e in events)
    released = sum("unpinned_time" in e for e in events)
    if pins != released:
        raise ValueError(f"unbalanced pins {folder}")
    if not opts:
        if pins:
            raise ValueError("baseline pin")
        return pins
    meta = read(folder / "continuum_meta.json")
    if (any(meta["config"][k] != v for k, v in opts.items())
            or meta["history_preload"]["samples"] != 3460):
        raise ValueError(f"wrong effective policy {folder}")
    decisions = [e["ttl_rule"] for e in events if "ttl_rule" in e]
    if len(decisions) != (3 if probe else 488) or set(decisions) != {opts["ttl"]}:
        raise ValueError(f"missing decisions {folder}")
    if policy in ("always_hold", "cost_release") and pins != len(decisions):
        raise ValueError(f"missing unbounded holds {folder}")
    return pins


def key(target, policy, repeat):
    return f"{target}/{policy}/{repeat}"


def plan(target, rounds, policies, verified):
    if not rounds or min(rounds) < 1 or max(rounds) > 3 or len(set(rounds)) != len(rounds):
        raise ValueError("choose distinct repetitions in 1..3")
    if len(set(policies)) != len(policies) or set(policies) - set(POLICIES):
        raise ValueError("invalid policy selection")
    cohort = ORIGINAL_TARGETS if target in ORIGINAL_TARGETS else (target,)
    if max(rounds) > 1 and any(key(device, p, 1) not in verified for device in cohort for p in POLICIES):
        raise ValueError(f"audit round 1 on {cohort} first")
    for repeat in rounds:
        order = list(POLICIES)
        if repeat == 2:
            order.reverse()
        if repeat == 3:
            order = order[4:] + order[:4]
        for policy in order:
            if policy in policies and key(target, policy, repeat) not in verified:
                yield policy, repeat


def measurement(target, policy, repeat):
    details = dict(policy=policy, repeat=repeat, flags=flags_for(target, policy))
    if target == "v6e" and policy == "cost":
        profile = ROOT / "calibration" / target / "prefill_profile.json"
        details["profile_sha256"] = sha(profile)
        if hw.ROOT == Path("/data/src/hpml-team10") and sha(Path(settings(target, policy)["profile"])) != details["profile_sha256"]:
            raise ValueError("worker prefill profile differs from archived v6e calibration")
    if policy in ("bnow", "ema", "dist", "cost_release"):
        details["calibration_sha256"] = read(ROOT / "calibration" / target / "verified.json")["sha256"]
    return job(target, TAGS.get(policy, policy + "_c16"), **details)


def measure(prefix, target, tasks, verified):
    from audit_campaign import audit
    if not tasks:
        raise ValueError("empty worker")
    claim(prefix, target)
    checks = f"{prefix}/checks"
    baseline = hw.preflight(checks + "/baseline", BASE)
    verify_policy(baseline.parent, target, "baseline", True)
    repeat = hw.preflight(checks + "/repeat", BASE, baseline)
    verify_policy(repeat.parent, target, "baseline", True)
    hw.upload(checks)
    passed = {"baseline"}
    for policy, rep in tasks:
        row, cfg = measurement(target, policy, rep)
        flags = row["flags"]
        if policy not in passed:
            tokens = hw.preflight(f"{checks}/{policy}", flags, baseline)
            verify_policy(tokens.parent, target, policy, True)
            hw.upload(checks)
            passed.add(policy)
        name = f"{prefix}/{policy}/r{rep}"
        hw.execute(name, row, cfg, flags, target)
        path = hw.RESULTS / name
        record = audit(path, target, row["summary_sha256"], cfg)
        pins = verify_policy(path, target, policy)
        if record["missing_ttft"] or workload(path) != verified["v5e/baseline/1"]["workload"]:
            raise ValueError("different session replay or missing timestamps")
        (path / "validated.json").write_text(json.dumps(dict(pins=pins, workload=workload(path))))
        hw.upload(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=TARGETS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", metavar="FRESH_PREFIX")
    mode.add_argument("--execute", metavar="FRESH_PREFIX")
    p.add_argument("--rounds", type=int, nargs="+", default=[1])
    p.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    opts = p.parse_args()
    if opts.calibrate:
        calibrate(opts.calibrate, opts.target)
        return
    verified = read(ROOT / "index.json")
    tasks = list(plan(opts.target, opts.rounds, opts.policies, verified))
    print(tasks, flush=True)
    if opts.execute:
        measure(opts.execute, opts.target, tasks, verified)


if __name__ == "__main__":
    main()
