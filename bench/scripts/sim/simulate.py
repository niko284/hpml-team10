"""Simulate one replay (scripts/replay.py) against the real vLLM/Continuum scheduler, no GPU.

Same workload options as replay.py (same sessions, order, tool gaps and closed-loop admission),
plus the server policy. Writes requests.jsonl, sessions.jsonl and summary.json in replay.py's
format (summary built by the same code), so scripts/compare.py reads simulated runs unchanged.
summary.json gets "simulated": {...} with the timing model, policy and simulator run time.

  python -I scripts/sim/simulate.py --policy continuum --source swebench --concurrency 5 \
      --num-sessions 64 --seed 0 --gap-seed 0 --gap-model data/gap_models/tracelab_claude_v0.0.1.json \
      --gap-cap 60 --block-size 32 --max-context 32768 --out runs/sim/.../replay

Event model (one engine core, as in vLLM's EngineCoreProc busy loop):
  client  send turn i at   last_end + gap  (last_end = client receipt of turn i-1's last token)
  engine  request added at the first step boundary >= send + frontend_in(prompt)
  step    schedule() at t0; update_from_output() at t0 + sched + exec; outputs leave at
          tu = t0 + sched + exec + update; next step at tu + gap; idle engine waits for input
  client  first token at tu + frontend_first(prompt); last token at tu + frontend_last(prompt)
  empty steps (nothing runnable) skip ahead to the next arrival / pin expiry, unless the
          scheduler's state changed (then the next step follows immediately, like the busy loop)
"""

import argparse
import heapq
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # scripts/ (replay.py)
sys.path.insert(0, HERE)

import replay  # noqa: E402  (workload loading, gap resampling, oracle, summary: shared code)
from engine import SimEngine  # noqa: E402
from policies import POLICIES, configure_policy  # noqa: E402
from timing import TimingModel  # noqa: E402


class Session:
    __slots__ = ("s", "job_id", "i", "ids", "t_start", "last_end", "gap_total", "recs", "cur")

    def __init__(self, s, tag):
        self.s, self.job_id = s, f"{s['session_id']}#{tag}"
        self.i, self.ids, self.recs, self.gap_total = 0, [], [], 0.0
        self.cur = None


def run(args, *, prepared_sessions=None, sched_policy=None, manifest=None, engine_type=SimEngine):
    """Run a replay. Campaigns may supply ordered, gap-resampled sessions and policy settings."""
    try:
        if sched_policy is None:
            sched_policy = configure_policy(args.policy, pin_ttl=args.pin_ttl, kappa=args.kappa,
                                            prefill_tps=args.prefill_tps, cost_table=args.cost_table,
                                            b_halflife=args.b_halflife)
    except ValueError as e:
        raise SystemExit(str(e))
    tm = TimingModel(args.timing_model)
    sessions = prepared_sessions
    if sessions is None:
        sessions = replay.load_sessions(args.trace, args.source, args.max_context, args.max_output,
                                        args.min_turns)
        random.Random(args.seed).shuffle(sessions)
        sessions = sessions[: args.num_sessions]
        if args.gap_model != "trace":
            replay.resample_gaps(sessions, json.load(open(args.gap_model)), args.gap_seed, args.gap_cap)
    if args.session_rate:
        raise SystemExit("open-loop (--session-rate) is not simulated yet")

    eng = engine_type(sched_policy, model=args.model, num_blocks=args.num_gpu_blocks, block_size=args.block_size,
                    max_model_len=args.max_context, max_num_batched_tokens=args.max_num_batched_tokens,
                    max_num_seqs=args.max_num_seqs, hash_algo=args.hash_algo,
                    kv_cache_dtype=args.kv_cache_dtype)
    if not sessions:
        raise ValueError("empty trace selection")
    clock = eng.clock
    oracle = replay.InfiniteCacheOracle(args.block_size)
    t_begin = clock.t
    wall0 = time.time()

    ev = []          # client-side events: (time, seq, kind, payload)
    seq = [0]

    def push(t, kind, payload):
        seq[0] += 1
        heapq.heappush(ev, (t, seq[0], kind, payload))

    arrivals = []    # (engine time, seq, Request): heap of requests on their way to the engine
    by_req = {}      # request_id -> (Session, send time)
    results = []
    req_log, sess_log = [], []
    queue = list(sessions)
    active = 0
    nreq = [0]

    def start_session(t):
        nonlocal active
        sess = Session(queue.pop(0), args.tag)
        sess.t_start = sess.last_end = t
        active += 1
        push(t, "send", sess)

    def send(sess, t):
        turn = sess.s["turns"][sess.i]
        sess.ids = sess.ids[: turn["prefix_len"]] + turn["new_ids"]
        n = len(sess.s["turns"])
        is_last = sess.i == n - 1
        ideal = oracle.lookup_and_insert(sess.ids)
        rid = f"cmpl-sim-{nreq[0]}"
        nreq[0] += 1
        t_eng = t + tm.frontend_in(len(sess.ids))
        req = eng.make_request(rid, sess.job_id, list(sess.ids), turn["output_length"], is_last,
                               turn["tool"] or "", arrival_time=t_eng)
        sess.cur = {"job_id": sess.job_id, "turn": sess.i, "send": t, "ttft": None, "e2e": None,
                    "prompt_tokens": len(sess.ids), "cached_tokens": 0, "ideal_cached_tokens": ideal,
                    "output_tokens": turn["output_length"],
                    "pre_gap": turn["pre_gap"] * args.time_scale if sess.i else 0.0, "tool": turn["tool"],
                    "pre_gap_trace": turn.get("pre_gap_trace", turn["pre_gap"]) if sess.i else 0.0,
                    "gap_kind": turn.get("gap_kind")}
        by_req[rid] = sess
        seq[0] += 1
        heapq.heappush(arrivals, (t_eng, seq[0], req))

    def done(sess, t):
        nonlocal active
        rec = sess.cur
        rec["e2e"] = t - rec["send"]
        sess.recs.append(rec)
        req_log.append(rec)
        sess.last_end = t
        sess.i += 1
        if sess.i < len(sess.s["turns"]):
            gap = sess.s["turns"][sess.i]["pre_gap"] * args.time_scale
            sess.gap_total += gap
            push(t + gap, "send", sess)
            return
        srec = {"job_id": sess.job_id, "source": sess.s["source"], "turns": len(sess.recs),
                "planned_turns": len(sess.s["turns"]), "start": sess.t_start, "end": t,
                "jct": t - sess.t_start, "gap_time": sess.gap_total,
                "service_time": t - sess.t_start - sess.gap_total,
                "prompt_tokens": sum(r["prompt_tokens"] for r in sess.recs),
                "cached_tokens": sum(r["cached_tokens"] for r in sess.recs)}
        sess_log.append(srec)
        results.append(srec)
        active -= 1
        if queue:
            start_session(t)

    def client_until(t):
        """Process client events with time <= t (in time order)."""
        while ev and ev[0][0] <= t:
            te, _, kind, p = heapq.heappop(ev)
            if kind == "send":
                send(p, te)
            elif kind == "done":
                done(p, te)

    for _ in range(min(args.concurrency, len(queue))):
        start_session(clock.t)

    steps = 0
    while ev or arrivals or eng.has_requests():
        # 1) input queue: requests that reached the engine by now
        client_until(clock.t)
        n_added, added_tokens = 0, 0
        while arrivals and arrivals[0][0] <= clock.t:
            _, _, req = heapq.heappop(arrivals)
            eng.add_request(req)
            n_added += 1
            added_tokens += req.num_prompt_tokens
        if not eng.has_requests():
            # idle engine blocks on its input queue: jump to the next client event / arrival
            nxt = min([x[0] for x in (ev[:1] + arrivals[:1])], default=None)
            if nxt is None:
                break
            clock.t = max(clock.t, nxt)
            continue
        # 2) one engine step
        t0 = clock.t
        state0 = eng.state()
        out, batch, info = eng.schedule()
        d_s = tm.sched_time(len(batch), info["n_waiting_before"], info["n_pinned_before"],
                            info["new_prompt_blocks"])
        if out.total_num_scheduled_tokens == 0:
            # nothing runnable (memory full of pins / waiting on arrivals): the real engine spins
            # on empty steps; skip ahead to the next thing that can change the scheduler's state
            eng.update(out)
            if eng.state() != state0:
                # schedule() changed state without running anything (e.g. Continuum released a
                # pin because nothing was running): the next spin step can make progress
                clock.t += d_s + tm.update_time(0, 0) + tm.gap_time(n_added, added_tokens)
                continue
            cands = [x[0] for x in (ev[:1] + arrivals[:1])]
            pe = eng.next_pin_expiry(clock.t)
            if pe is not None:
                cands.append(pe)
            if not cands:
                if eng.has_requests():
                    raise RuntimeError("simulated engine is stuck: requests but nothing can run")
                continue
            clock.t = max(clock.t + d_s, min(cands))
            continue
        d_x = tm.exec_time(batch)
        clock.t = t0 + d_s + d_x
        outs = eng.update(out)
        n_fin = sum(1 for o in outs if o[2])
        clock.t += tm.update_time(len(batch), n_fin)
        tu = clock.t
        for rid, ntok, fin, ncached in outs:
            sess = by_req[rid]
            rec = sess.cur
            if ntok and rec["ttft"] is None:
                rec["ttft"] = tu + tm.frontend_first(rec["prompt_tokens"]) - rec["send"]
            if fin:
                rec["cached_tokens"] = ncached
                eng.counters["prompt_tokens"] += rec["prompt_tokens"]
                # the stream is ordered: the last chunk never arrives before the first
                t_done = max(tu + tm.frontend_last(rec["prompt_tokens"]), rec["send"] + rec["ttft"])
                push(t_done, "done", sess)
                del by_req[rid]
        clock.t = tu + tm.gap_time(n_added, added_tokens)
        steps += 1

    if (len(results) != len(sessions) or len(req_log) != sum(len(s["turns"]) for s in sessions)
            or eng.state()[1:] != (0, 0, 0)):
        raise RuntimeError("incomplete simulated workload or live scheduler state")
    wall = clock.t - t_begin
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "requests.jsonl"), "w") as f:
        for r in req_log:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "sessions.jsonl"), "w") as f:
        for r in sess_log:
            f.write(json.dumps(r) + "\n")
    if manifest is None:
        manifest = replay.client_manifest(args)
    capacity = args.num_gpu_blocks * args.block_size
    summary = replay.build_summary(args, manifest, results, req_log, t_begin, wall, capacity,
                                   dict(eng.counters))
    summary["simulated"] = {
        "policy": args.policy, "scheduling_policy": sched_policy[0],
        "additional_config": sched_policy[1],
        "timing_model": args.timing_model, "timing_model_meta": tm.meta,
        "cost_ttl": eng.cost_ttl_stats(),
        "engine_steps": steps, "sim_seconds": time.time() - wall0,
        # Continuum's own event log (same as the server's scheduler_timestamps)
        "continuum_events": eng.continuum_event_counts(),
    }
    if hasattr(eng, "telemetry"):
        summary["simulated"]["telemetry"] = eng.telemetry()
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    return summary


def main():
    ap = replay.workload_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--policy", required=True, choices=POLICIES, help="scripts/policies.py")
    ap.add_argument("--kappa", type=float, default=None,
                    help="cost_release threshold (VLLM_CONTINUUM_KAPPA, default 1)")
    ap.add_argument("--prefill-tps", type=float, default=None,
                    help="cost_release: prefill tokens/s (VLLM_CONTINUUM_PREFILL_TPS, required)")
    ap.add_argument("--b-halflife", type=float, default=None,
                    help="ema/dist: half-life of the B estimate in samples (default 20)")
    ap.add_argument("--cost-table", default=None,
                    help="cost-based TTL policies: f(L, B) table from scripts/sim/cost_table.py")
    ap.add_argument("--pin-ttl", type=float, default=None,
                    help="finite static TTL in seconds")
    ap.add_argument("--timing-model", required=True)
    ap.add_argument("--num-gpu-blocks", type=int, default=2243, help="KV blocks (exp1 server: 2243 x 32)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--kv-cache-dtype", default="fp8", choices=["fp8", "auto"],
                    help="server KV dtype (exp1: fp8; TPU runs: auto = bf16)")
    ap.add_argument("--hash-algo", default="sha256", choices=["sha256", "builtin"],
                    help="prefix-cache block hash (server default sha256; builtin is faster, same behavior)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    args.tag = args.tag or os.path.basename(os.path.normpath(args.out))
    s = run(args)
    if not args.quiet:
        keys = ("wall_time", "pressure_mean", "jct_mean", "jct_p90", "service_mean", "ttft_p90",
                "reuse_efficiency", "prefill_amplification")
        print(json.dumps({k: s[k] for k in keys} | {"preempt": s["server_counters_delta"]["num_preemptions"],
                                                    "sim_s": round(s["simulated"]["sim_seconds"], 1),
                                                    "steps": s["simulated"]["engine_steps"]}, indent=1))


if __name__ == "__main__":
    main()
