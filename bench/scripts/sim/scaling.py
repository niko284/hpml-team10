"""32K multi-device concurrency experiment. Run prepare, then worker(s) in a fresh OUT."""
import argparse
import collections
import gc
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

import simulate
from cost_table import reload_cost
from simulate import SimEngine, TimingModel, replay

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/scaling32"
DATA = ROOT / "bench/data"
SOURCES = ("gaia", "codex", "swebench")
DEVICES = ("l4", "a100", "v5e", "v6e")
POLICIES = ("cost", "dist", "cost_release", "paper_ttl", "bnow", "ema", "baseline", "pins_first")
SEEDS = (0, 2, 3)
SESSIONS = {"gaia": 93, "codex": 144, "swebench": 144}
BLOCKS = {12: 1193, 16: 1591, 24: 2387, 32: 3182, 48: 4773}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def signature(rows):
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def workloads(out):
    """Keep calibration IDs out. Draw disjoint core subsets where possible."""
    traces = Path(os.environ["TRACES"])
    gaps = DATA / "gap_models/tracelab_claude_v0.0.1.json"
    history = DATA / "tool_history/tracelab_cap60.json"
    for src, dst in ((gaps, "gaps.json"), (history, "history.json")):
        (out / dst).write_bytes(src.read_bytes())
    model = read(gaps)
    index = {}
    for source in SOURCES:
        path = traces / ("codex.jsonl.gz" if source == "codex" else "sessions.jsonl.gz")
        digest = replay.sha256_file(path, decompress=True)
        excluded = set()
        if source == "swebench":
            calib = replay.load_sessions(path, source, 16384, 128, 5)
            for seed in (1, 32):
                items = calib.copy()
                random.Random(seed).shuffle(items)
                excluded.update(x["session_id"] for x in items[:24])
        raw = replay.load_sessions(path, source, 32768, None, 5)
        pool = [x for x in raw if x["session_id"] not in excluded]
        assert len(set(x["session_id"] for x in pool)) == len(pool) >= SESSIONS[source]
        used = set()
        for seed in SEEDS:
            ordered = pool.copy()
            random.Random(seed).shuffle(ordered)
            if len(pool) >= 3 * 48:
                ordered.sort(key=lambda s: s["session_id"] in used)
            ordered = ordered[:SESSIONS[source]]
            used.update(s["session_id"] for s in ordered[:144 if len(pool) >= 432 else 48])
            # Copy mutable turn records. Preserve the raw gap for every independent draw.
            selected = [dict(s, turns=[dict(t) for t in s["turns"]]) for s in ordered]
            replay.resample_gaps(selected, model, seed, 60.)
            name = f"{source}-{seed}"
            with gzip.open(out / "private" / (name + ".gz"), "wt", compresslevel=1) as f:
                for s in selected:
                    f.write(json.dumps(s) + "\n")
            for n in (48, SESSIONS[source]):
                rows = [[s["session_id"], i, t["prompt_len"], t["output_length"], t["tool"],
                         t["pre_gap"] * 1.0 if i else 0.] for s in selected[:n] for i, t in enumerate(s["turns"])]
                index[f"{name}-{n}"] = dict(source=source, seed=seed, sessions=n, eligible=len(raw),
                    available=len(pool), requests=len(rows), sha256=signature(rows),
                    ids=[s["session_id"] for s in selected[:n]], trace_sha256=digest,
                    gap_sha256=sha(gaps), prompt=sum(r[2] for r in rows), output=sum(r[3] for r in rows))
        print(source, len(pool), "eligible after calibration exclusions", flush=True)
    write(out / "inputs.json", index)


def grid():
    for d in DEVICES:
        yield d, "core", 8, 1591
        for c, b in itertools.product((12, 16, 24), (12, 16, 24)):
            if d != "v5e" or b <= 16:
                yield d, "core", c, BLOCKS[b]
        if d in ("a100", "v6e"):
            for c, b in itertools.product((16, 32, 48), repeat=2):
                yield d, "extended", c, BLOCKS[b]


def plan():
    jobs = {}
    for device, series, c, blocks in grid():
        for source, seed, policy in itertools.product(SOURCES, SEEDS, POLICIES):
            n = 48 if series == "core" else SESSIONS[source]
            if series == "extended":
                phase = 6
            elif seed == 0 and c == 16 and blocks == 1591 and policy == "cost":
                phase = 0
            elif seed == 0 and c == 16 and blocks == 1591 and policy in POLICIES[:4]:
                phase = 1
            elif seed == 0 and c == 24 and blocks >= 1591 and policy in POLICIES[:4]:
                phase = 2
            elif blocks in (BLOCKS.get(c), 1591) and policy in POLICIES[:4]:
                phase = 3
            elif policy in POLICIES[:4]:
                phase = 4
            else:
                phase = 5
            key = f"{device}-{source}-{n}-{c}-{blocks}-{seed}-{policy}"
            assert key not in jobs and 32768 < blocks * 32 and n >= c
            jobs[key] = dict(phase=phase, series=series, device=device, source=source, n=n,
                             agents=c, blocks=blocks, seed=seed, policy=policy)
    return dict(sorted(jobs.items(), key=lambda kv: (kv[1]["phase"], kv[1]["seed"],
                POLICIES.index(kv[1]["policy"]), SOURCES.index(kv[1]["source"]), kv[0])))


def prepare(out):
    if (out / "plan.json").exists():
        raise FileExistsError("Use a fresh directory. The existing inputs are locked.")
    for name in ("private", "models", "runs", "busy", "failed", "ok"):
        (out / name).mkdir(exist_ok=True, mode=0o700)
    for d in DEVICES:
        for kind in ("timing", "cold"):
            filename = f"{kind}_{d}.json"
            (out / "models" / filename).write_bytes((CONFIG / filename).read_bytes())
        tm = TimingModel(str(CONFIG / f"timing_{d}.json"))
        L = list(range(128, 32769, 128))
        B = list(range(49 if d in ("a100", "v6e") else 25))
        cost = [[round(reload_cost(tm, length, b, 2048, 8192), 6) for b in B] for length in L]
        assert all(math.isfinite(v) and v > 0 for row in cost for v in row)
        write(out / "models" / f"table_{d}.json", dict(L=L, B=B, cost=cost,
              meta=dict(max_num_batched_tokens=2048, decode_context=8192, units="seconds",
                        timing_model=f"timing_{d}.json", padding=tm.padding.spec)))
    workloads(out)
    jobs = plan()
    print(collections.Counter(j["phase"] for j in jobs.values()))
    write(out / "plan.json", jobs)



class MeasuredEngine(SimEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = set()
        self.returns = collections.Counter()
        self.decode = collections.Counter()
        self.queued = 0
        self.occupancy = 0.
        self.steps = 0

    def add_request(self, req):
        if req.job_id in self.seen:
            self.returns[len(self.scheduler.running)] += 1
        self.seen.add(req.job_id)
        super().add_request(req)

    def schedule(self):
        holding = len(self.scheduler.kv_holding_waiting)
        out, batch, info = super().schedule()
        if batch:
            scheduled = out.num_scheduled_tokens.items()
            decodes = sum(n == 1 and self.scheduler.requests[r].num_computed_tokens >
                          self.scheduler.requests[r].num_prompt_tokens for r, n in scheduled)
            self.decode[decodes] += 1
            self.queued += info["n_waiting_before"] + holding
            self.occupancy += self.scheduler.kv_cache_manager.usage
            self.steps += 1
        return out, batch, info

    def telemetry(self):
        def mean(hist):
            return sum(k * v for k, v in hist.items()) / hist.total()
        return dict(return_hist=self.returns, decode_hist=self.decode, return_B=mean(self.returns),
                    decode_B=mean(self.decode), queued=self.queued/self.steps,
                    kv_usage=self.occupancy/self.steps)


def policy_config(out, device, policy, rate):
    if policy == "baseline":
        return "fcfs", {}
    cfg = dict(history=str(out / "history.json"))
    if policy in ("cost", "pins_first"):
        cfg.update(ttl="cost", profile=str(out / "models" / f"cold_{device}.json"))
        if policy == "pins_first":
            cfg.update(pin_release="before_preempt")
    elif policy == "cost_release":
        cfg.update(ttl=policy, prefill_tps=rate, kappa=2)
    else:
        batch = {"paper_ttl": "zero", "dist": "dist", "ema": "ema", "bnow": "now"}[policy]
        cfg.update(ttl="table", profile=str(out / "models" / f"table_{device}.json"),
                   batch=batch, halflife=20.)
    return "continuum", {"continuum": cfg}


def evaluate(out, key, j, expected, provenance):
    source, seed, n, device, policy = (j[k] for k in ("source", "seed", "n", "device", "policy"))
    path = out / "private" / f"{source}-{seed}.gz"
    with gzip.open(path, "rt") as f:
        sessions = [json.loads(line) for line in itertools.islice(f, n)]
    assert [s["session_id"] for s in sessions] == expected["ids"]
    folder = out / "runs" / key
    rate = read(out / "models" / f"cold_{device}.json")["prefill_tps"]
    cfg = policy_config(out, device, policy, rate)
    args = argparse.Namespace(
        model=os.environ["MODEL"], trace=str(path), source=source, seed=seed, gap_seed=seed,
        gap_model=str(out / "gaps.json"), gap_cap=60., time_scale=1., session_rate=None,
        num_sessions=n, min_turns=5, max_output=None, max_context=32768, concurrency=j["agents"],
        block_size=32, num_gpu_blocks=j["blocks"], max_num_batched_tokens=2048, max_num_seqs=256,
        hash_algo="sha256", kv_cache_dtype="auto", tag=key, out=str(folder), policy=policy,
        timing_model=str(out / "models" / f"timing_{device}.json"),
        cost_table=str(out / "models" / f"table_{device}.json"), b_halflife=20., pin_ttl=None,
        prefill_tps=rate if policy == "cost_release" else None, kappa=2 if policy == "cost_release" else None)
    info = dict(provenance, workload=expected["sha256"], raw_trace_sha256=expected["trace_sha256"],
                prepared_sha256=sha(path), gap_sha256=expected["gap_sha256"])
    x = simulate.run(args, prepared_sessions=sessions, sched_policy=cfg, manifest=info,
                     engine_type=MeasuredEngine)
    counters = x["server_counters_delta"]
    assert x["requests_failed"] == 0 and x["sessions"] == n
    assert x["requests_ok"] == expected["requests"] == counters["request_success"]
    assert x["prompt_tokens"] == expected["prompt"] == counters["prompt_tokens"]
    assert expected["output"] == counters["generation_tokens"]
    assert x["kv_capacity_tokens"] == j["blocks"] * 32
    sim = x["simulated"]
    ev = sim["continuum_events"]
    assert ev.get("pinned_time", 0) == ev.get("unpinned_time", 0)
    tele = sim["telemetry"]
    assert sum(tele["return_hist"].values()) == expected["requests"] - n
    assert sum(tele["decode_hist"].values()) == sim["engine_steps"]
    reqs = [json.loads(r) for r in (folder / "requests.jsonl").read_bytes().splitlines()]
    assert sum(r["output_tokens"] for r in reqs) == expected["output"]
    actual = signature([[r["job_id"].rsplit("#", 1)[0], r["turn"], r["prompt_tokens"],
                         r["output_tokens"], r["tool"], r["pre_gap"]] for r in reqs])
    assert actual == expected["sha256"], (actual, expected["sha256"])
    sess = [json.loads(r) for r in (folder / "sessions.jsonl").read_bytes().splitlines()]
    assert len(sess) == n and sum(s["planned_turns"] for s in sess) == len(reqs)
    assert abs(statistics.mean(s["end"] - s["start"] for s in sess) - x["jct_mean"]) < 1e-7
    fields = ("jct_mean", "jct_p90", "wall_time", "pressure_mean", "requests_ok", "pressure_p90",
              "ttft_p90", "cache_hit_rate", "prefill_tokens_computed", "prefill_amplification")
    row = dict(key=key, **j, kv_tokens=j["blocks"]*32, workload=actual,
               **{k: x[k] for k in fields}, preemptions=counters["num_preemptions"],
               sessions_per_s=n/x["wall_time"], seconds=sim["sim_seconds"],
               full_fraction=(sorted(s["end"] for s in sess)[n-j["agents"]] -
                              min(s["start"] for s in sess))/x["wall_time"],
               **{k: tele[k] for k in ("decode_B", "return_B", "kv_usage", "queued")})
    assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
    write(out / "ok" / (key + ".json"), row)
    print("PASS", key, x["requests_ok"], round(x["jct_mean"], 2), flush=True)


def worker(out):
    from vllm.config import SchedulerConfig
    from vllm.v1.core.sched import scheduler
    assert __debug__ and SchedulerConfig.scheduler_reserve_full_isl
    inputs = read(out / "inputs.json")
    jobs = read(out / "plan.json")
    files = [Path(__file__), Path(simulate.__file__), Path(replay.__file__), Path(scheduler.__file__),
             Path(scheduler.__file__).parents[1] / "estimate_with_func.py",
             Path(__file__).with_name("engine.py"), Path(__file__).with_name("timing.py"),
             out / "history.json", out / "plan.json", out / "inputs.json", Path(os.environ["MODEL"]) / "config.json",
             *sorted((out / "models").glob("*.json"))]
    provenance = {"hashes": {p.name: sha(p) for p in files}, "admission_full_input": True}
    try:
        with (out / "provenance.json").open("x") as stream:
            json.dump(provenance, stream)
    except FileExistsError:
        time.sleep(0.2)
        assert read(out / "provenance.json") == provenance, "Run inputs or source changed"
    while not (out / "STOP").exists():
        if any((out / "failed").glob("*.json")):
            return
        done = {p.stem for p in (out / "ok").glob("*.json")}
        pending = [k for k in jobs if k not in done]
        if not pending:
            return
        phase = jobs[pending[0]]["phase"]
        for key in pending:
            if jobs[key]["phase"] != phase:
                time.sleep(2)
                break
            lock = out / "busy" / (key + ".json")
            try:
                with lock.open("x") as f:
                    json.dump({"pid": os.getpid(), "start": time.time()}, f)
            except FileExistsError:
                continue
            if (out / "ok" / lock.name).exists():
                lock.unlink()
                continue
            j = jobs[key]
            print("START", key, flush=True)
            try:
                expected = inputs[f"{j['source']}-{j['seed']}-{j['n']}"]
                evaluate(out, key, j, expected, provenance)
            except BaseException:
                traceback.print_exc()
                write(out / "failed" / lock.name, dict(error=traceback.format_exc(), job=j))
                return
            finally:
                lock.unlink()
            gc.collect()
            break
        else:
            time.sleep(2)
            continue


if __name__ == "__main__":
    {"prepare": prepare, "worker": worker}[sys.argv[1]](Path(os.environ["OUT"]))
