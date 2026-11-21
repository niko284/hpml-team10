"""Replay pre-tokenized agent sessions (from prepare_traces.py) against a
vLLM-compatible /v1/completions server.

Each session runs its turns strictly in order: turn N is sent pre_gap[N]
seconds after turn N-1's last token, with max_tokens = output_length and
ignore_eos so decode work matches the original trace. Sessions are admitted
either closed-loop (--concurrency N active sessions) or open-loop
(--session-rate, Poisson arrivals).

Every request carries Continuum's fields: job_id, is_last_step and
this_func_call (the tool the original agent called next; "" = none).

Outputs in --out: requests.jsonl, sessions.jsonl, summary.json.
"""

import argparse
import asyncio
import gzip
import json
import os
import random
import re
import statistics
import time

import aiohttp

COUNTERS = ("prefix_cache_queries", "prefix_cache_hits", "num_preemptions",
            "prompt_tokens", "generation_tokens", "request_success")


def load_sessions(path, source, max_context, max_output, min_turns):
    sessions = []
    with gzip.open(path, "rt") as f:
        for line in f:
            s = json.loads(line)
            if source != "all" and s["source"] != source:
                continue
            turns = []
            for t in s["turns"]:
                out = min(t["output_length"], max_output) if max_output else t["output_length"]
                out = max(out, 1)
                if max_context and t["prompt_len"] + out > max_context:
                    break  # truncate: later turns only grow
                turns.append({**t, "output_length": out})
            if len(turns) >= min_turns:
                sessions.append({**s, "turns": turns})
    return sessions


async def scrape(http, base_url):
    text = await (await http.get(f"{base_url}/metrics")).text()
    out = {}
    for name in COUNTERS:
        vals = re.findall(rf"^vllm:{name}_total{{[^}}]*}} ([0-9.e+]+)$", text, re.M)
        out[name] = sum(float(v) for v in vals) if vals else None
    return out


async def complete(http, args, prompt_ids, max_tokens, job_id, is_last, tool):
    body = {
        "model": args.model, "prompt": prompt_ids, "max_tokens": max_tokens,
        "min_tokens": max_tokens, "ignore_eos": True, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
        "job_id": job_id, "is_last_step": is_last, "this_func_call": tool,
    }
    t0 = time.time()
    ttft, usage = None, None
    async with http.post(f"{args.base_url}/v1/completions", json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if ttft is None and chunk.get("choices") and chunk["choices"][0].get("text"):
                ttft = time.time() - t0
            if chunk.get("usage"):
                usage = chunk["usage"]
    return t0, ttft, time.time(), usage


async def run_session(http, args, s, req_log, sess_log):
    job_id = f"{s['session_id']}#{args.tag}"
    ids, n = [], len(s["turns"])
    t_start = time.time()
    last_end = t_start
    gap_total = 0.0
    recs = []
    for i, t in enumerate(s["turns"]):
        if i > 0:
            gap = t["pre_gap"] * args.time_scale
            gap_total += gap
            await asyncio.sleep(max(0.0, last_end + gap - time.time()))
        ids = ids[: t["prefix_len"]] + t["new_ids"]
        is_last = i == n - 1
        ideal = args.oracle.lookup_and_insert(ids)
        try:
            t0, ttft, t1, usage = await complete(
                http, args, ids, t["output_length"], job_id, is_last, t["tool"] or "")
        except Exception as e:  # noqa: BLE001 - record and end this session
            req_log.write(json.dumps({"job_id": job_id, "turn": i, "error": str(e)}) + "\n")
            break
        last_end = t1
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        rec = {"job_id": job_id, "turn": i, "send": t0, "ttft": ttft, "e2e": t1 - t0,
               "prompt_tokens": len(ids), "cached_tokens": cached,
               "ideal_cached_tokens": ideal, "output_tokens": t["output_length"],
               "pre_gap": t["pre_gap"] * args.time_scale if i else 0.0, "tool": t["tool"]}
        recs.append(rec)
        req_log.write(json.dumps(rec) + "\n")
    t_end = time.time()
    srec = {"job_id": job_id, "source": s["source"], "turns": len(recs), "planned_turns": n,
            "start": t_start, "end": t_end, "jct": t_end - t_start, "gap_time": gap_total,
            "service_time": t_end - t_start - gap_total,
            "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
            "cached_tokens": sum(r["cached_tokens"] for r in recs)}
    sess_log.write(json.dumps(srec) + "\n")
    req_log.flush(); sess_log.flush()
    return srec


class InfiniteCacheOracle:
    """Prefix cache that never evicts, shared by all sessions in the run and
    block-aligned like vLLM: tokens count as cached only in whole blocks, and
    the final prompt token is always recomputed."""

    def __init__(self, block_size):
        self.bs, self.seen = block_size, set()

    def lookup_and_insert(self, ids):
        h, hit, hits = None, True, 0
        for k in range(len(ids) // self.bs):
            h = hash((h, tuple(ids[k * self.bs:(k + 1) * self.bs])))
            if hit and h in self.seen:
                hits += self.bs
            else:
                hit = False
                self.seen.add(h)
        return min(hits, (len(ids) - 1) // self.bs * self.bs)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


async def main_async(args):
    sessions = load_sessions(args.trace, args.source, args.max_context, args.max_output, args.min_turns)
    random.Random(args.seed).shuffle(sessions)
    sessions = sessions[: args.num_sessions]
    print(f"{len(sessions)} sessions, {sum(len(s['turns']) for s in sessions)} turns")
    os.makedirs(args.out, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        if args.warmup:
            await complete(http, args, list(range(1000, 2000)), 16, "warmup", True, "")
        # Start from a cold prefix cache (needs VLLM_SERVER_DEV_MODE=1 on the server).
        r = await http.post(f"{args.base_url}/reset_prefix_cache")
        if r.status != 200:
            print(f"WARNING: could not reset prefix cache (HTTP {r.status}); results may be warm")
        before = await scrape(http, args.base_url)
        req_log = open(os.path.join(args.out, "requests.jsonl"), "w")
        sess_log = open(os.path.join(args.out, "sessions.jsonl"), "w")
        t0 = time.time()

        if args.session_rate:
            rng = random.Random(args.seed + 1)
            tasks = []
            for s in sessions:
                tasks.append(asyncio.create_task(run_session(http, args, s, req_log, sess_log)))
                await asyncio.sleep(rng.expovariate(args.session_rate))
            results = await asyncio.gather(*tasks)
        else:
            sem = asyncio.Semaphore(args.concurrency)

            async def gated(s):
                async with sem:
                    return await run_session(http, args, s, req_log, sess_log)
            results = await asyncio.gather(*(gated(s) for s in sessions))

        wall = time.time() - t0
        after = await scrape(http, args.base_url)
        req_log.close(); sess_log.close()

    delta = {k: (after[k] - before[k]) if None not in (after[k], before[k]) else None for k in COUNTERS}
    reqs = [json.loads(l) for l in open(os.path.join(args.out, "requests.jsonl"))]
    ok = [r for r in reqs if "error" not in r]
    jcts = [r["jct"] for r in results]
    svc = [r["service_time"] for r in results]
    ptok = sum(r["prompt_tokens"] for r in ok)
    ctok = sum(r["cached_tokens"] for r in ok)
    ideal = sum(r["ideal_cached_tokens"] for r in ok)
    summary = {
        "args": {k: v for k, v in vars(args).items() if k != "oracle"},
        "wall_time": wall, "sessions": len(results),
        "requests_ok": len(ok), "requests_failed": len(reqs) - len(ok),
        "jct_mean": statistics.mean(jcts), "jct_p50": pct(jcts, .5), "jct_p90": pct(jcts, .9),
        "service_mean": statistics.mean(svc), "service_p90": pct(svc, .9),
        "ttft_mean": statistics.mean(r["ttft"] for r in ok if r["ttft"] is not None),
        "ttft_p90": pct([r["ttft"] for r in ok if r["ttft"] is not None], .9),
        "prompt_tokens": ptok, "cached_tokens": ctok,
        "cache_hit_rate": ctok / ptok if ptok else None,
        "ideal_cache_hit_rate": ideal / ptok if ptok else None,
        # cached tokens vs. a never-evicting cache (1.0 = no reuse lost to eviction)
        "reuse_efficiency": ctok / ideal if ideal else None,
        "prefill_tokens_computed": ptok - ctok,
        # prefill computed vs. what a never-evicting cache would compute
        "prefill_amplification": (ptok - ctok) / (ptok - ideal) if ptok > ideal else None,
        "server_counters_delta": delta,
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    keys = ("wall_time", "jct_mean", "jct_p90", "service_mean", "ttft_mean", "ttft_p90",
            "cache_hit_rate", "ideal_cache_hit_rate", "reuse_efficiency", "prefill_amplification", "requests_failed")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    print("server:", delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="data/processed/qwen3/sessions.jsonl.gz")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--source", default="swebench", choices=["swebench", "gaia", "wildclaw", "all"])
    ap.add_argument("--num-sessions", type=int, default=20)
    ap.add_argument("--min-turns", type=int, default=5)
    ap.add_argument("--max-context", type=int, default=16384,
                    help="end a session before the first turn with prompt+output > this")
    ap.add_argument("--max-output", type=int, default=None, help="cap per-turn output tokens")
    ap.add_argument("--concurrency", type=int, default=4, help="active sessions (closed loop)")
    ap.add_argument("--session-rate", type=float, default=None, help="Poisson sessions/s (open loop)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="multiply every pre_gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16, help="server KV block size (oracle)")
    ap.add_argument("--tag", default=None, help="suffix for job_ids; defaults to out dir name")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.tag = args.tag or os.path.basename(os.path.normpath(args.out))
    args.oracle = InfiniteCacheOracle(args.block_size)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
