# Adapted from Team 10 continuum_gpu a7e4e8e for the unified serving engine.
"""Request-bucket microbenchmark for the TPU backend: what does a step cost as the number of
requests in it crosses vLLM's TPU request paddings (8, 16, 32, 64, 128)?

The agent runs can't tell: on a v5e-1 with Qwen3-4B, 99.8% of their engine steps held <= 8
requests (one padded bucket), because the KV cache fits only a few agent contexts. This client
builds the batches directly, against a server started like the calibration runs (same settings,
engine step log on, `baseline` policy), and measures per-step time from the step log:

  decode   n requests of `ctx` random tokens sent together, `--decode-tokens` output tokens each:
           after their prefill, ~decode-tokens steps of exactly n decodes. Grid: n = 1..20 and
           every bucket edge up to 130, ctx in --ctx, as many as fit in --fill x the KV cache.
  mixed    n requests decoding, plus prefills of L tokens (max_tokens 1) sent one after another
           while they decode: steps of n decodes + one prefill chunk, i.e. the f(L, B) of the
           cost-based TTL measured directly (B = n). L up to 16k, as far as the cache allows.

Trials run in a shuffled order (--seed), --reps times each, so drift can't masquerade as a bucket
effect. Prompts are random token ids, unique per request, so the prefix cache never hits.

Outputs, in <run>/ (the server's TEAM10_STEP_LOG must be <run>/engine_steps.jsonl):
  replay/requests.jsonl, replay/summary.json   the replay.py format, so the run can be added to
                                               scripts/sim/fit_timing.py's calibration runs
  bucket_analysis.json                          written by --analyze

  python -I scripts/tpu_bucket_bench.py --run runs/tpu_bucket            # against a live server
  python -I scripts/tpu_bucket_bench.py --run runs/tpu_bucket --analyze \\
      [--timing-model data/sim/timing_tpu_v5e.json]                      # offline, any machine
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sim"))

TPU_MIN_REQS = 8
DECODE_N = list(range(1, 21)) + [22, 24, 28, 30, 31, 32, 33, 34, 36, 40, 48, 56, 60, 62, 63, 64,
                                 65, 66, 68, 72, 80, 96, 112, 120, 126, 127, 128, 129, 130]
MIX_N = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 15, 16, 17, 18, 20, 24, 30, 31, 32, 33, 34, 40,
         48, 62, 63, 64, 65]
MIX_L = [256, 1024, 2048, 4096, 8192, 16384]
VOCAB = (100, 150000)   # Qwen3: ordinary tokens; specials start at 151643


def padded_reqs(n, max_num_seqs=256):
    """tpu_model_runner._get_padded_num_reqs_with_upper_limit."""
    res = TPU_MIN_REQS if n <= TPU_MIN_REQS else 1 << (n - 1).bit_length()
    return min(res, max(max_num_seqs, TPU_MIN_REQS))


# ---------------------------------------------------------------------------------------------
# client

class Client:
    def __init__(self, http, args, log):
        self.http, self.args, self.log = http, args, log
        self.rng = random.Random(args.seed)
        self.count = 0

    def prompt(self, n):
        return [self.rng.randrange(*VOCAB) for _ in range(n)]

    async def request(self, ids, max_tokens, job_id, on_first=None):
        """One streamed /v1/completions request with exactly max_tokens output tokens."""
        body = {"model": self.args.model, "prompt": ids, "max_tokens": max_tokens,
                "min_tokens": max_tokens, "ignore_eos": True, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}, "job_id": job_id, "is_last_step": True}
        t0 = time.time()
        ttft, usage = None, None
        async with self.http.post(f"{self.args.base_url}/v1/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if ttft is None and chunk.get("choices") and chunk["choices"][0].get("text"):
                    ttft = time.time() - t0
                    if on_first:
                        on_first()
                if chunk.get("usage"):
                    usage = chunk["usage"]
        if not usage or usage.get("completion_tokens") != max_tokens or usage.get("prompt_tokens") != len(ids):
            raise RuntimeError(f"{job_id}: incorrect token counts {usage}")
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if cached and job_id != "warmup":
            raise RuntimeError(f"{job_id}: unexpected cache hit")
        self.log.write(json.dumps({"job_id": job_id, "turn": 0, "send": t0, "ttft": ttft,
                                   "e2e": time.time() - t0, "prompt_tokens": len(ids),
                                   "cached_tokens": cached, "output_tokens": max_tokens}) + "\n")
        self.count += 1
        return cached

    async def decode_trial(self, n, ctx, rep):
        tag = f"bench:decode:ctx{ctx}:n{n}:r{rep}"
        await asyncio.gather(*(self.request(self.prompt(ctx), self.args.decode_tokens, f"{tag}:k{k}")
                               for k in range(n)))

    async def mixed_trial(self, n, rep, dec_tokens, Ls):
        """n decoders; while all of them decode, prefills of every L in Ls (shuffled)."""
        tag = f"bench:mixed:n{n}:r{rep}"
        started = asyncio.Event()
        first = [0]

        def on_first():
            first[0] += 1
            if first[0] == n:
                started.set()
        decoders = [asyncio.create_task(self.request(self.prompt(self.args.mix_ctx), dec_tokens,
                                                     f"{tag}:dec{k}", on_first)) for k in range(n)]
        if n:
            try:
                await asyncio.wait_for(started.wait(), timeout=180)
            except asyncio.TimeoutError:
                for task in decoders:
                    if task.done():
                        task.result()
                    else:
                        task.cancel()
                raise
        Ls = list(Ls)
        self.rng.shuffle(Ls)
        for L in Ls:
            if decoders and any(d.done() for d in decoders):
                print(f"  {tag}: decoders finished before L={L}; raise --mix-decode-tokens",
                      file=sys.stderr)
                raise RuntimeError("incomplete mixed trial")
            await self.request(self.prompt(L), 1, f"{tag}:L{L}")
            await asyncio.sleep(0.1)    # a few decode-only steps between prefills (the base)
        await asyncio.gather(*decoders)


def plan(args, capacity):
    """Shuffled trial list [(kind, params)] that fits in fill x capacity tokens."""
    room = args.fill * capacity
    trials = []
    for ctx in args.ctx:
        for n in DECODE_N:
            if n * (ctx + args.decode_tokens + args.block_size) <= room:
                trials += [("decode", (n, ctx, r)) for r in range(args.reps)]
    skipped = []
    for n in MIX_N:
        held = n * (args.mix_ctx + args.mix_decode_tokens + args.block_size)
        Ls = [L for L in MIX_L if held + L + args.block_size <= room]
        if not Ls:
            skipped.append(n)
            continue
        trials += [("mixed", (n, r, args.mix_decode_tokens if n else 0, Ls)) for r in range(args.reps)]
    random.Random(args.seed).shuffle(trials)
    return trials, skipped


def trial_connector():
    import aiohttp
    # The default pool caps decode trials at 100. Use a fresh socket per
    # request so long mixed trials cannot reuse expired keep-alive sockets.
    return aiohttp.TCPConnector(limit=max(max(DECODE_N), max(MIX_N) + 1), force_close=True)


async def run_bench(args):
    import aiohttp
    import replay
    out = os.path.join(args.run, "replay")
    os.makedirs(out, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    connector = trial_connector()
    async with aiohttp.ClientSession(timeout=timeout, connector=connector, read_bufsize=1 << 23) as http:
        capacity, block = await replay.kv_capacity(http, args.base_url)
        if not capacity:
            sys.exit("could not read the KV capacity from /metrics")
        if block != args.block_size:
            sys.exit(f"server block size {block} != --block-size {args.block_size}")
        trials, skipped = plan(args, capacity)
        est = sum(1 for k, _ in trials if k == "decode") * 3 + sum(1 for k, _ in trials if k == "mixed") * 25
        print(f"KV capacity {capacity} tokens; {len(trials)} trials (~{est / 60:.0f} min); "
              f"mixed n skipped (no room): {skipped}")
        if args.dry_run:
            return
        manifest = _manifest()
        t_begin = time.time()
        with open(os.path.join(out, "requests.jsonl"), "w") as log:
            c = Client(http, args, log)
            await c.request(list(range(1000, 2000)), 16, "warmup")
            for i, (kind, p) in enumerate(trials):
                if kind == "decode":
                    await c.decode_trial(*p)
                else:
                    await c.mixed_trial(*p)
                log.flush()
                await asyncio.sleep(0.3)   # idle gap: trials don't share steps
                if i % 25 == 0:
                    print(f"  {i + 1}/{len(trials)} trials, {time.time() - t_begin:.0f} s", flush=True)
        summary = {"args": vars(args), "manifest": manifest, "kv_capacity_tokens": capacity,
                   "trials": len(trials), "requests": c.count, "mixed_skipped_n": skipped,
                   "wall_time": time.time() - t_begin}
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"done: {c.count} requests in {summary['wall_time'] / 60:.1f} min")


def _manifest():
    """replay.client_manifest without the trace / gap-model fields (no trace here)."""
    import replay
    import platform
    import subprocess
    root = os.path.dirname(HERE)

    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    return {"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
            "python": sys.version.split()[0], "argv": sys.argv,
            "project_git_commit": sh(["git", "-C", root, "rev-parse", "HEAD"]) or replay.shipped_commit(root),
            "project_git_dirty": bool(sh(["git", "-C", root, "status", "--porcelain", "--", ".", ":!runs"]))}


# ---------------------------------------------------------------------------------------------
# analysis (offline)

def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def analyze(args):
    adds, steps = {}, []
    with open(os.path.join(args.run, "engine_steps.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            (adds.__setitem__(r["i"], r) if "add" in r else steps.append(r))
    tm = None
    if args.timing_model:
        from timing import TimingModel
        tm = TimingModel(args.timing_model)

    def trial_of(i):
        job = adds.get(i, {}).get("job") or ""
        return job.rsplit(":", 1)[0] if job.startswith("bench:") else None

    dec = {}        # (ctx, n) -> [ms]; decode-only steps of exactly the trial's n requests
    dec_pred = {}
    mix_base = {}   # mixed trial -> [ms] of its decode-only steps (n decoders)
    mix_chunks = {} # (trial, L) -> [(exec s, batch)]
    for s in steps:
        if not s["r"]:
            continue
        trials = {trial_of(e[3]) for e in s["r"]}
        if len(trials) != 1 or None in trials:
            continue
        t = trials.pop()
        parts = t.split(":")
        ms = (s["tx"] - s["ts"]) * 1e3
        batch = [(n, c, nt) for n, c, nt, _ in s["r"]]
        if parts[1] == "decode":
            ctx, n = int(parts[2][3:]), int(parts[3][1:])
            if len(s["r"]) == n and all(e[0] == 1 for e in s["r"]):
                dec.setdefault((ctx, n), []).append(ms)
                if tm:
                    dec_pred.setdefault((ctx, n), []).append(tm.exec_time(batch) * 1e3)
        else:
            n = int(parts[2][1:])
            pre = [e for e in s["r"] if e[0] > 1]
            if not pre and len(s["r"]) == n:
                mix_base.setdefault(t, []).append(ms)
            elif len(pre) == 1 and len(s["r"]) == n + 1:
                L = int((adds[pre[0][3]].get("job") or "").rsplit(":L", 1)[1])
                mix_chunks.setdefault((t, L), []).append((ms / 1e3, batch))

    out = {"decode": [], "mixed": []}
    print("## decode-only steps: median execute time (ms) by requests per step\n")
    hdr = "| ctx | n | padded | steps | median | p10 | p90 |" + (" model |" if tm else "")
    print(hdr + "\n|" + "---|" * (hdr.count("|") - 1))
    for (ctx, n) in sorted(dec):
        v = dec[(ctx, n)]
        row = {"ctx": ctx, "n": n, "padded": padded_reqs(n, args.max_num_seqs), "steps": len(v),
               "median_ms": statistics.median(v), "p10_ms": q(v, .1), "p90_ms": q(v, .9)}
        if tm:
            row["model_ms"] = statistics.median(dec_pred[(ctx, n)])
        out["decode"].append(row)
        print(f"| {ctx} | {n} | {row['padded']} | {len(v)} | {row['median_ms']:.2f} | "
              f"{row['p10_ms']:.2f} | {row['p90_ms']:.2f} |" + (f" {row['model_ms']:.2f} |" if tm else ""))

    # f(L, B) measured: own time (sum of its chunk steps) + B x (chunk step - decode-only step)
    print("\n## mixed: measured reload cost f(L, B) = own + B x interference (s)\n")
    agg = {}
    for (t, L), chunks in mix_chunks.items():
        n = int(t.split(":")[2][1:])
        base = statistics.median(mix_base[t]) / 1e3 if mix_base.get(t) else 0.0
        own = sum(x for x, _ in chunks)
        f = own + n * sum(x - base for x, _ in chunks)
        pred = None
        if tm:
            pb = statistics.median(tm.exec_time([b for b in batch if b[0] == 1]) for _, batch in chunks) if n else 0
            pred = sum(tm.exec_time(b) for _, b in chunks) + n * sum(tm.exec_time(b) - pb for _, b in chunks)
        agg.setdefault((n, L), []).append((f, own, base, len(chunks), pred))
    hdr = "| B | L | trials | chunks | f(L,B) | own | decode step ms | f / f(L,0) |" + (" model f |" if tm else "")
    print(hdr + "\n|" + "---|" * (hdr.count("|") - 1))
    f0 = {L: statistics.median(x[0] for x in v) for (n, L), v in agg.items() if n == 0}
    for (n, L) in sorted(agg):
        v = agg[(n, L)]
        row = {"B": n, "L": L, "trials": len(v), "chunks": statistics.median(x[3] for x in v),
               "f_s": statistics.median(x[0] for x in v), "own_s": statistics.median(x[1] for x in v),
               "decode_step_ms": statistics.median(x[2] for x in v) * 1e3,
               "padded_reqs": padded_reqs(n + 1, args.max_num_seqs)}
        if tm:
            row["model_f_s"] = statistics.median(x[4] for x in v)
        ratio = row["f_s"] / f0[L] if f0.get(L) else float("nan")
        out["mixed"].append(row)
        print(f"| {n} | {L} | {len(v)} | {row['chunks']:.0f} | {row['f_s']:.3f} | {row['own_s']:.3f} | "
              f"{row['decode_step_ms']:.1f} | {ratio:.1f} |" + (f" {row['model_f_s']:.3f} |" if tm else ""))
    path = os.path.join(args.run, "bucket_analysis.json")
    json.dump(out | {"timing_model": args.timing_model}, open(path, "w"), indent=1)
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run directory (TEAM10_STEP_LOG = <run>/engine_steps.jsonl)")
    ap.add_argument("--analyze", action="store_true", help="analyze <run>'s step log (no server)")
    ap.add_argument("--timing-model", default=None, help="--analyze: also print this model's predictions")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen3-4B")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--ctx", type=int, nargs="+", default=[128, 1024, 4096],
                    help="decode: prompt lengths (KV read per decode)")
    ap.add_argument("--decode-tokens", type=int, default=64, help="decode: output tokens per request")
    ap.add_argument("--mix-ctx", type=int, default=256, help="mixed: decoders' prompt length")
    ap.add_argument("--mix-decode-tokens", type=int, default=300,
                    help="mixed: decoders' output tokens (must outlast the prefills)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--fill", type=float, default=0.85, help="use at most this share of the KV cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()
    if args.analyze:
        analyze(args)
    else:
        asyncio.run(run_bench(args))


if __name__ == "__main__":
    main()
