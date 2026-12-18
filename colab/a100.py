"""Colab A100 replay driver, isolated from the VM and bucket launchers."""

import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import time
import uuid
import zipfile
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BENCH = ROOT / "bench"
S = BENCH / "scripts"
sys.path.insert(0, str(S))
import a100_reference
import audit_campaign
import campaign
import matched
import matched_fit
import replay


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(*cmd, **kwargs):
    subprocess.run(list(map(str, cmd)), cwd=BENCH, check=True, **kwargs)


def say(*args):
    print(*args, flush=True)


REF = read(ROOT / "reference.json")
GAP = "data/gap_models/tracelab_claude_v0.0.1.json"
HISTORY = str(BENCH / "data/tool_history/tracelab_cap60.json")
TRACES = {
    "swebench": "facf97c7bc718cb4551af537507cca2d128069df8fe24f8116998f6068caf516",
    "codex": "279f943109ef4c0aeaf41b1b0fd43187fcaa48f1f04a62b1d30a3864d80178f6",
}
BATCH = {"bnow": "now", "ema": "ema", "dist": "dist"}
COMMON = [
    "--served-model-name",
    "Qwen3-4B",
    "--port",
    "8000",
    "--enable-prefix-caching",
    "--enable-prompt-tokens-details",
    "--generation-config",
    "vllm",
]


def workload(which, seed=0):
    codex = which == "codex"
    path = ROOT / "traces" / ("codex.jsonl.gz" if codex else "sessions.jsonl.gz")
    check(
        replay.sha256_file(path, decompress=True) == TRACES[which],
        "Trace hash mismatch",
    )
    n, c, count, ctx = (108, 27, 806, 32768) if codex else (48, 16, 536, 16384)
    if seed:
        c, count = matched.CAL[seed]
        n = 24
    a = dict(
        source=which,
        num_sessions=n,
        concurrency=c,
        min_turns=5,
        seed=seed,
        block_size=32,
        max_context=ctx,
        gap_seed=0,
        gap_model="trace" if codex else GAP,
        gap_cap=None if codex else 60.0,
        time_scale=0.05 if seed else 1.0,
        max_output=128 if seed else None,
        warmup=True,
        settle=10.0,
    )
    sessions = replay.load_sessions(path, which, ctx, a["max_output"], 5)
    random.Random(seed).shuffle(sessions)
    sessions = sessions[:n]
    if not codex:
        replay.resample_gaps(sessions, read(BENCH / GAP), 0, 60.0)
    records = []
    for s in sessions:
        ids = []
        for i, t in enumerate(s["turns"]):
            ids = ids[: t["prefix_len"]] + t["new_ids"]
            check(len(ids) == t["prompt_len"], "Malformed trace prefix")
            records.append(
                [
                    s["session_id"],
                    i,
                    len(ids),
                    t["output_length"],
                    t["tool"],
                    t["pre_gap"] * a["time_scale"] if i else 0.0,
                ]
            )
    check(len(sessions) == n and len(records) == count, "Unexpected replay shape")
    digest = hashlib.sha256(json.dumps(sorted(records)).encode()).hexdigest()
    pt = sum(r[2] for r in records)
    ot = sum(r[3] for r in records)
    if not seed:
        check(
            (pt, ot) == ((18399416, 314336) if codex else (6339344, 79646)),
            "Unexpected token totals",
        )
        if not codex:
            check(digest == REF["workload"], "Different matched workload")
    return dict(
        args=a,
        trace=str(path),
        requests=count,
        sessions=n,
        trace_sha256=TRACES[which],
        digest=digest,
        prompt=pt,
        output=ot,
        ids=[s["session_id"] for s in sessions],
    )


def plan(which):
    if which == "codex":
        return [(p, 1) for p in BATCH]
    done = {matched.key("a100", p, 1) for p in matched.POLICIES}
    return list(matched.plan("a100", [1], matched.POLICIES, set())) + list(
        matched.plan("a100", [2, 3], matched.POLICIES, done)
    )


def options(which, p, cal):
    if p == "baseline":
        return {}
    if which == "codex":
        return dict(
            ttl="table",
            profile=str(ROOT / "codex_table.json"),
            batch=BATCH[p],
            halflife=10,
        )
    opts = {"ttl": "static" if p == "continuum" else p, "history": HISTORY}
    if p == "cost":
        opts["profile"] = str(cal / "prefill_profile.json")
    if p in BATCH:
        opts.update(
            ttl="table", batch=BATCH[p], profile=str(cal / "cost.json"), halflife=20
        )
    if p == "cost_release":
        opts.update(kappa=2, prefill_tps=read(cal / "fit.json")["prefill_tps"])
    return opts


def flags(which, opts, steps=False):
    if which == "codex":
        base = [
            "--max-model-len",
            "32768",
            "--gpu-memory-utilization",
            "0.95",
            "--kv-cache-dtype",
            "auto",
            "--block-size",
            "32",
            "--num-gpu-blocks-override",
            "6599",
        ]
    else:
        base = matched.BASE.copy()
    base += [
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "256",
        "--scheduler-reserve-full-isl",
    ]
    if steps:
        base += ["--no-async-scheduling"]
    if opts:
        base += [
            "--scheduling-policy",
            "continuum",
            "--additional-config",
            json.dumps({"continuum": opts}),
        ]
    return COMMON + base


def gpu_environment(which):
    """Use the wheel's matching CUDA toolkit, even if Colab provides a different one."""
    toolchain = Path(sysconfig.get_path("purelib")) / "nvidia/cu13"
    env = {
        "CUDA_HOME": str(toolchain),
        "CUDA_PATH": str(toolchain),
        "PATH": os.pathsep.join(
            [
                str(toolchain / "bin"),
                str(Path(sys.executable).parent),
                os.environ["PATH"],
            ]
        ),
        "PYTHONHASHSEED": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "MAX_JOBS": "3",
    }
    if which == "swebench":
        env["VLLM_BATCH_INVARIANT"] = "1"
    for version_number in (13, 12, 11, 14):
        compiler = shutil.which(f"g++-{version_number}")
        if compiler:
            env["NVCC_CCBIN"] = compiler
            break
    return env


def verify_events(d, opts, n):
    events = [
        e
        for j, history in read(d / "scheduler_timestamps").items()
        if j != "warmup"
        for e in history
    ]
    pins = sum("pinned_time" in e for e in events)
    check(pins == sum("unpinned_time" in e for e in events), "Unbalanced pins")
    if opts:
        meta = read(d / "continuum_meta.json")
        check(
            all(meta["config"][k] == v for k, v in opts.items()),
            "Policy configuration mismatch",
        )
        if "history" in opts:
            check(meta["history_preload"]["samples"] == 3460, "History mismatch")
        decisions = [e["ttl_rule"] for e in events if "ttl_rule" in e]
        check(
            len(decisions) == n and set(decisions) == {opts["ttl"]},
            "Wrong TTL decisions",
        )
        if opts["ttl"] in ("always_hold", "cost_release"):
            check(pins == n, "Missing pins")
    else:
        check(not pins, "LRU unexpectedly pinned")
    return pins


def build(steps):
    dest = Path(sysconfig.get_path("purelib")) / "vllm/v1/engine/core.py"
    check(Path(sys.prefix) == WORK / "venv", "Use the isolated Colab interpreter")
    src = ROOT / ("steps" if steps else "measure") / "core.py"
    if sha(src) != sha(dest):
        shutil.copyfile(src, dest)
    for pyc in dest.parent.glob("__pycache__/core.*.pyc"):
        pyc.unlink()
    for p in (ROOT / "overlay").rglob("*.py"):
        check(
            sha(p)
            == sha(
                Path(sysconfig.get_path("purelib")) / p.relative_to(ROOT / "overlay")
            ),
            "Serving code changed",
        )
    return REF["step" if steps else "engine"]


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=110)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise RuntimeError("Server failed to shut down cleanly")
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)


def capture_sizes(folder):
    evidence = folder / "resolved_scheduler.json"
    if evidence.is_file():
        return tuple(read(evidence)["cudagraph_capture_sizes"])
    return matched_fit.capture_sizes((folder / "server.log").read_text(errors="replace"))


def server_tag(folder):
    return "hpml-" + hashlib.sha256(str(folder).encode()).hexdigest()[:16]


def verify_scheduler(folder, opts, steps):
    """Check resolved runtime values. Do not infer them from requested flags."""
    expected = dict(
        policy="continuum" if opts else "fcfs",
        async_scheduling=not steps,
        max_num_batched_tokens=2048,
        max_num_seqs=256,
    )
    logs = (folder / "server.log").read_text(errors="replace")
    lines = re.findall(r"Scheduler: policy=[^\r\n]+", logs)
    signature = "Scheduler: " + " ".join(f"{k}={v}" for k, v in expected.items())
    for line in lines:
        check(signature == line.rstrip(), f"Expected {signature}, observed {line}")
    sizes = None
    if steps and "cudagraph_capture_sizes" in logs:
        sizes = list(matched_fit.capture_sizes(logs))
    if lines and (not steps or sizes):
        source = "server.log"
        actual = expected
    else:
        say("Startup log incomplete. Checking the live vLLM scheduler configuration.")
        source = "/server_info?config_format=json"
        with urlopen("http://127.0.0.1:8000" + source, timeout=90) as resp:
            reply = json.load(resp)
        check(
            reply["vllm_env"].get("VLLM_LOGGING_PREFIX") == server_tag(folder),
            "A different server answered on port 8000. Stop other cell 4 runs.",
        )
        cfg = reply["vllm_config"]
        expected["scheduler_reserve_full_isl"] = True
        actual = {k: cfg["scheduler_config"].get(k) for k in expected}
        check(actual == expected, f"Expected scheduler {expected}, observed {actual}")
        if steps:
            live = cfg["compilation_config"]["cudagraph_capture_sizes"]
            check(not sizes or sizes == live, "Conflicting CUDA graph capture sizes")
            sizes = live
    evidence = dict(source=source, scheduler=actual)
    if steps:
        check(
            isinstance(sizes, list) and sizes
            and all(type(n) is int and n > 0 for n in sizes)
            and sorted(set(sizes)) == sizes,
            f"Invalid CUDA graph capture sizes: {sizes}",
        )
        evidence["cudagraph_capture_sizes"] = sizes
    write(folder / "resolved_scheduler.json", evidence)
    say("Verified", signature, "via", source)


@contextlib.contextmanager
def server(d, which, opts, steps, gpu):
    d.mkdir(parents=True, exist_ok=False)
    args = flags(which, opts, steps)
    say("Starting", d.name, "on port 8000. First start can take several minutes.")
    engine = build(steps)
    with socket.socket() as sock:
        check(sock.connect_ex(("127.0.0.1", 8000)) != 0, "Port 8000 already in use")
    env = dict(
        os.environ,
        RUN_OUTPUT_DIR=str(d),
        VIRTUAL_ENV=sys.prefix,
        PYTHONUNBUFFERED="1",
        VLLM_CONFIGURE_LOGGING="1",
        VLLM_LOGGING_PREFIX=server_tag(d),
        VLLM_LOGGING_STREAM="ext://sys.stderr",
        VLLM_LOGGING_COLOR="0",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_LOGGING_LEVEL="INFO",
        VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="60",
        VLLM_CACHE_ROOT=str(WORK / "cache" / engine / which / "vllm"),
    )
    for k in ["VLLM_BATCH_INVARIANT", "TEAM10_STEP_LOG", "HF_TOKEN", "VLLM_LOGGING_CONFIG_PATH"]:
        env.pop(k, None)
    gpu_env = gpu_environment(which)
    env.update(gpu_env)
    for k, subdir in [
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
    ]:
        env[k] = str(WORK / "cache" / engine / which / subdir)
    if steps:
        env["TEAM10_STEP_LOG"] = str(d / "engine_steps.jsonl")
    model = (WORK / "model_path").read_text().strip()
    write(
        d / "run_info.json",
        dict(
            accelerator="nvidia-tesla-a100",
            gpu=gpu,
            dev=True,
            vllm_fork_commit=engine,
            vllm_base_commit=REF["base"],
            hpml_team10_commit=REF["project"],
            base_image_digest=None,
            image="colab-venv",
            model=model,
            serve_args=args,
            batch_invariant=gpu_env.get("VLLM_BATCH_INVARIANT") == "1",
            gpu_environment={k: v for k, v in gpu_env.items() if k != "PATH"},
            admission_full_input=True,
            model_revision=Path(model).name,
            runtime=runtime,
            packages={
                name: version(name) for name in ("torch", "transformers", "vllm")
            },
            runner_sha256=sha(__file__),
            started_utc=time.strftime("%FT%TZ", time.gmtime()),
        ),
    )
    log = d / "server.log"
    cmd = [
        Path(sys.executable).parent / "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        *args,
    ]
    with log.open("w") as stream:
        proc = subprocess.Popen(
            cmd,
            cwd=BENCH,
            env=env,
            start_new_session=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            start = time.monotonic()
            next_report = 60
            while True:
                if time.monotonic() - start > next_report:
                    say("Waiting for server", next_report, "s")
                    next_report += 60
                check(proc.poll() is None, "Server exited before becoming ready")
                check(time.monotonic() - start < 1800, "Timeout starting vLLM")
                try:
                    with urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(3)
            with urlopen("http://127.0.0.1:8000/metrics", timeout=20) as resp:
                cache = next(
                    s
                    for s in resp.read().decode().splitlines()
                    if s.startswith("vllm:cache_config_info")
                )
            (d / "cache_config_info.txt").write_text(cache)
            fields = dict(re.findall(r'(\w+)="([^"]*)"', cache))
            expected = 6599 if which == "codex" else 1591
            check(
                int(fields["num_gpu_blocks"]) == expected
                and int(fields["block_size"]) == 32
                and fields["cache_dtype"] == "auto"
                and fields["enable_prefix_caching"] == "True"
                and int(fields["kv_cache_size_tokens"]) == 32 * expected,
                "KV capacity mismatch",
            )
            verify_scheduler(d, opts, steps)
            yield
            check(proc.poll() is None, "Serving process exited during replay")
        finally:
            stop(proc)


def measure(d, which, cfg, policy, repeat, opts, gpu, steps=False):
    a = {
        **cfg["args"],
        "tag": f"{policy}_c{cfg['args']['concurrency']}_s{cfg['args']['seed']}",
    }
    origin = dict(
        workload=which,
        settings=cfg,
        policy=policy,
        repeat=repeat,
        options=opts,
        config_hash=sha(ROOT / "reference.json"),
        runner=sha(__file__),
    )
    if opts.get("profile"):
        origin["profile_hash"] = sha(opts["profile"])
    source = hashlib.sha256(json.dumps(origin, sort_keys=True).encode()).hexdigest()
    with server(d, which, opts, steps, gpu):
        write(d / "origin.json", dict(origin, summary_sha256=source))
        flags_ = campaign.replay_flags(a)
        flags_[-1] = cfg["trace"]
        with campaign.utilization(d, "a100"):
            run(sys.executable, "-u", S / "replay.py", "--out", d / "replay", *flags_)
    summary = read(d / "replay/summary.json")
    cap = 211168 if which == "codex" else 50912
    check(
        summary["kv_capacity_tokens"] == cap
        and summary["prompt_tokens"] == cfg["prompt"],
        "Capacity or input drift",
    )
    check(all(summary["args"][k] == v for k, v in a.items()), "Wrong replay arguments")
    check(matched.workload(d) == cfg["digest"], "Workload digest mismatch")
    check(
        summary["server_counters_delta"]["generation_tokens"] == cfg["output"],
        "Generated token total mismatch",
    )
    if which == "swebench":
        check(
            summary["manifest"]["gap_model"]["sha256"] == sha(BENCH / GAP),
            "Wrong tool delays",
        )
    check(
        summary["server_counters_delta"]["num_preemptions"] is not None,
        "Missing preemption metric",
    )
    pins = verify_events(d, opts, cfg["requests"] - cfg["sessions"])
    if steps:
        check((d / "engine_steps.jsonl").stat().st_size > 0, "No step log")
        capture_sizes(d)
    write(d / "complete.json", dict(source=source, validated_requests=cfg["requests"]))
    proof = audit_campaign.audit(d, "a100", source, cfg)
    check(proof["missing_ttft"] == 0, "Missing first-token times")
    write(d / "validated.json", dict(proof, workload=cfg["digest"], pins=pins))
    say(
        "Validated",
        policy,
        repeat,
        summary["requests_ok"],
        "requests, mean JCT",
        round(summary["jct_mean"], 2),
        "s",
    )
    return dict(
        policy=policy,
        repeat=repeat,
        requests=cfg["requests"],
        mean_jct_s=summary["jct_mean"],
        p90_jct_s=summary["jct_p90"],
        preemptions=summary["server_counters_delta"]["num_preemptions"],
        hit_rate=summary["cache_hit_rate"],
        seconds=summary["wall_time"],
        kv_tokens=cap,
    )


def probe(d, which, opts, steps, gpu, ref=None):
    with server(d, which, opts, steps, gpu):
        run(
            sys.executable,
            S / "check_tokens.py",
            d / "tokens.json",
            *([ref] if ref else []),
        )
    verify_events(d, opts, 3)
    return d / "tokens.json"


def fit(d, inputs):
    d.mkdir()
    shapes = set()
    for path in inputs:
        shapes.add(capture_sizes(path))
        with (path / "engine_steps.jsonl").open() as f:
            count = 0
            for line in f:
                event = json.loads(line)
                if "add" in event:
                    continue
                check(
                    event["t0"] <= event["ts"] <= event["tx"] <= event["tu"],
                    "Invalid step order",
                )
                count += 1
            check(count > 0, "No engine step times")
    check(len(shapes) == 1, "Capture sizes differ")
    run(
        sys.executable,
        S / "sim/fit_timing.py",
        *inputs,
        "--capture-sizes",
        *shapes.pop(),
        "--block-size",
        32,
        "--out",
        d / "timing.json",
    )
    run(
        sys.executable,
        S / "sim/cost_table.py",
        "--timing-model",
        d / "timing.json",
        "--out",
        d / "cost.json",
        "--max-len",
        16384,
        "--b-max",
        16,
    )
    t = read(d / "cost.json")
    matched_fit.validate_table(t)
    write(
        d / "fit.json",
        dict(
            prefill_tps=4096 / t["cost"][t["L"].index(4096)][0],
            sha256=sha(d / "cost.json"),
            step_hashes=[sha(p / "engine_steps.jsonl") for p in inputs],
        ),
    )


def profile(d, gpu):
    with server(d, "swebench", {}, False, gpu):
        run(
            sys.executable,
            S / "profile_prefill.py",
            "--out",
            d / "prefill_profile.json",
        )
    p = read(d / "prefill_profile.json")
    check(len(p["cold"]) >= 3 and p["cold_fit_net_of_overhead"], "Invalid prefill fit")


def localzip(folder):
    return Path(shutil.make_archive(str(folder), "zip", root_dir=folder))


class Checkpoints:
    def __init__(self, save, identity):
        self.save = save
        self.save.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.records = {}
        # A final JSON marker is published only after the run ZIP survives a read-back.
        for f in self.save.glob("*.ok.json"):
            obj = read(f)
            check(
                obj["identity"] == identity,
                "Different bundle/GPU. Use a separate study folder.",
            )
            name = obj["name"]
            check(
                f.name == name + ".ok.json"
                and sha(save / (name + ".zip")) == obj["sha256"],
                f"Corrupt checkpoint {name}",
            )
            self.records[name] = obj

    def record(self, name, d, result=None):
        check(name not in self.records, "Already completed")
        archive = localzip(d)
        tmp = self.save / (name + ".partial-" + uuid.uuid4().hex)
        shutil.copyfile(archive, tmp)
        digest = sha(archive)
        check(sha(tmp) == digest, "Drive checksum mismatch")
        marker = self.save / (name + ".ok.json")
        check(not marker.exists(), "Another writer completed this run")
        tmp.replace(self.save / (name + ".zip"))
        obj = dict(name=name, identity=self.identity, sha256=digest, metrics=result)
        temp = marker.with_suffix(".tmp")
        write(temp, obj)
        temp.replace(marker)
        self.records[name] = obj
        say("Saved to Drive:", name)
        self.csv()

    def restore(self, name, path):
        check(name in self.records, "Missing calibration")
        with zipfile.ZipFile(self.save / (name + ".zip")) as z:
            z.extractall(path)

    def csv(self):
        rows = [
            {"run": name, **o["metrics"]}
            for name, o in sorted(self.records.items())
            if o["metrics"]
        ]
        if not rows:
            return
        temp = self.save / "measurements.tmp"
        with temp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        temp.replace(self.save / "measurements.csv")


def perform(args):
    global runtime
    which = args.study
    cfg = workload(which)
    tasks = plan(which)
    check(
        len(tasks) == (3 if which == "codex" else 24) and len(set(tasks)) == len(tasks),
        "Invalid plan",
    )
    check(int(args.limit) >= 0, "Negative run limit")
    calwork = {}
    if which == "swebench":
        seen = set(cfg["ids"])
        for seed in matched.CAL:
            w = calwork[seed] = workload(which, seed)
            check(seen.isdisjoint(w["ids"]), "Calibration/test overlap")
            seen.update(w["ids"])
    else:
        t = read(ROOT / "codex_table.json")
        check(
            t["L"][-1] == 32768
            and t["B"] == list(range(257))
            and all(len(row) == 257 and min(row) >= 0 for row in t["cost"]),
            "Invalid Codex table",
        )
    say(
        "Study",
        which,
        "sessions",
        cfg["sessions"],
        "requests",
        cfg["requests"],
        "workload",
        cfg["digest"],
    )
    say("Order:", ", ".join(f"{p}/{r}" for p, r in tasks))
    a100_reference.validate(sys.modules[__name__], which, cfg)
    if args.plan:
        return
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    check("A100" in gpu and "\n" not in gpu, "Expected one A100")
    runtime = uuid.uuid4().hex[:12]
    root = WORK / "attempts" / runtime
    root.mkdir(parents=True)
    save = Path(args.save) / which
    state = Checkpoints(
        save,
        dict(
            bundle=args.bundle,
            study=which,
            gpu=gpu.split(",")[0],
            batch_invariant=which == "swebench",
            workload=cfg["digest"],
        ),
    )

    def key(p, r):
        return f"r{r}-{p}"

    todo = [(p, r) for p, r in tasks if key(p, r) not in state.records]
    for p, r in todo:
        if r == 1:
            check(
                not any(k.startswith(("r2-", "r3-")) for k in state.records),
                "Round 1 incomplete",
            )
    say(len(todo), "of", len(tasks), "remaining")
    state.csv()
    if not todo:
        return
    if args.limit:
        todo = todo[: args.limit]

    def checks(steps):
        label = "cal-checks" if steps else "checks"
        d = root / label
        say("Two independent baseline servers:", label)
        ref = probe(d / "first", which, {}, steps, gpu)
        probe(d / "repeat", which, {}, steps, gpu, ref)
        state.record(label + "-" + runtime, d)
        return ref

    try:
        cal = root / "calibration"
        if calwork:
            missing = [k for k in calwork if f"fit_s{k}" not in state.records]
            if missing:
                checks(True)
            for seed in missing:
                name = f"fit_s{seed}"
                say("Calibrating with seed", seed)
                measure(root / name, which, calwork[seed], "baseline", 0, {}, gpu, True)
                state.record(name, root / name)
            if "table" not in state.records:
                paths = []
                for seed in calwork:
                    name = f"fit_s{seed}"
                    if seed not in missing:
                        state.restore(name, root / name)
                    paths.append(root / name)
                fit(cal, paths)
                state.record("table", cal)
            else:
                state.restore("table", cal)
            check(
                sha(cal / "cost.json") == read(cal / "fit.json")["sha256"],
                "Wrong calibration table",
            )
        ref = checks(False)
        if calwork:
            if "profile" not in state.records:
                say("Profiling the A100 prefill cost")
                profile(root / "profile", gpu)
                state.record("profile", root / "profile")
            else:
                state.restore("profile", root / "profile")
            shutil.copyfile(
                root / "profile/prefill_profile.json", cal / "prefill_profile.json"
            )
        passed = {"baseline"}
        for p, r in todo:
            if r > 1:
                check(
                    all(key(k, 1) in state.records for k in matched.POLICIES),
                    "Finish round one first",
                )
            name = key(p, r)
            opts = options(which, p, cal)
            if p not in passed:
                say("Checking policy against baseline:", p)
                test = root / ("probe-" + p)
                probe(test, which, opts, False, gpu, ref)
                state.record("probe-" + p + "-" + runtime, test)
                passed.add(p)
            say("Timing", name)
            result = measure(root / name, which, cfg, p, r, opts, gpu)
            state.record(name, root / name, result)
        say(
            "Completed",
            len(tasks) - sum(key(*t) not in state.records for t in tasks),
            "of",
            len(tasks),
        )
    except BaseException:
        logs = sorted(root.rglob("server.log"), key=lambda p: p.stat().st_mtime)
        if logs:
            say(logs[-1], logs[-1].read_text(errors="replace")[-3500:])
        say(
            "Stopped. Local attempt:", root, "Completed Drive checkpoints are retained."
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["codex", "swebench"], required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save")
    parser.add_argument("--bundle")
    args = parser.parse_args()
    if not args.plan and not (args.save and args.bundle):
        parser.error("Pass --save and --bundle")
    perform(args)
