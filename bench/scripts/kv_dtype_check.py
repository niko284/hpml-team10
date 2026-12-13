# Adapted from Team 10 continuum_gpu a7e4e8e for the unified serving engine.
"""Measure what a KV-cache setting (dtype / attention backend) costs, against a
running server started by serve.sh. Used to decide whether an FP8 KV cache is
acceptable for the retention experiments.

Prompts are real trace contexts: for each picked session, the full prompt of
the last turn whose context fits --target-len. Three measurements:

  quality  per-token prompt NLL (prompt_logprobs, teacher-forced over the trace
           text) and a greedy continuation (no ignore_eos) whose token ids are
           compared across configs by compare mode
  prefill  cold TTFT (prefix cache reset before each request, max_tokens=1)
  decode   seconds per output token at that context (ignore_eos, --decode-tokens)

  python -I scripts/kv_dtype_check.py --phase speed   --out runs/kvdtype/<config>/speed.json
  python -I scripts/kv_dtype_check.py --phase quality --out runs/kvdtype/<config>/quality.json

prompt_logprobs materializes fp32 logits for a whole prefill chunk (2048 tokens x
152k vocab = 1.2 GiB), which does not fit next to a full KV cache: run the quality
phase on a server with less KV memory and smaller chunks (GPU_UTIL=0.80
--max-num-batched-tokens 512). That changes neither the stored K/V values nor
their dtype, so NLLs stay comparable across configs; speed must be measured on
the serving config.
  python -I scripts/kv_dtype_check.py --compare runs/kvdtype/<reference> runs/kvdtype/<other>...
"""

import argparse
import gzip
import json
import random
import statistics
import time

import requests


def pick_prompts(trace, sources, per_source, target_len, seed):
    out = []
    for src in sources:
        cands = []
        with gzip.open(trace, "rt") as f:
            for line in f:
                s = json.loads(line)
                if s["source"] != src:
                    continue
                ids, best = [], None
                for t in s["turns"]:
                    ids = ids[: t["prefix_len"]] + t["new_ids"]
                    if len(ids) + 512 > target_len:
                        break
                    best = list(ids)
                if best and len(best) > target_len // 2:
                    cands.append((s["session_id"], best))
        random.Random(seed).shuffle(cands)
        out += [{"source": src, "session_id": sid, "ids": ids} for sid, ids in cands[:per_source]]
    return out


def post(base, body):
    r = requests.post(f"{base}/v1/completions", json=body, timeout=1800)
    r.raise_for_status()
    data = r.json()
    usage = data["usage"]
    if usage["prompt_tokens"] != len(body["prompt"]):
        raise ValueError("prompt token count differs")
    if body.get("ignore_eos") and usage["completion_tokens"] != body["max_tokens"]:
        raise ValueError("incomplete decode")
    return data


def reset(base):
    requests.post(f"{base}/reset_prefix_cache", timeout=60).raise_for_status()


def measure(args):
    base, model = args.base_url, args.model
    prompts = pick_prompts(args.trace, args.sources, args.per_source, args.target_len, args.seed)
    if len(prompts) != len(args.sources) * args.per_source:
        raise ValueError("missing test prompts")
    post(base, {"model": model, "prompt": list(range(1000, 2000)), "max_tokens": 16})  # warmup
    res = []
    for p in prompts:
        ids, rec = p["ids"], {"source": p["source"], "session_id": p["session_id"], "len": len(p["ids"])}
        if args.phase == "quality":
            quality(base, model, ids, rec, args)
        else:
            speed(base, model, ids, rec, args)
        res.append(rec)
    out = {"args": vars(args), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prompts": res}
    json.dump(out, open(args.out, "w"))


def quality(base, model, ids, rec, args):
    # teacher-forced NLL over the prompt (first token has no logprob)
    reset(base)
    j = post(base, {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                    "prompt_logprobs": 0})
    lps = [next(iter(d.values()))["logprob"] for d in j["choices"][0]["prompt_logprobs"][1:]]
    if len(lps) != len(ids) - 1:
        raise ValueError("missing teacher-forced prompt scores")
    rec["nll_mean"] = -statistics.mean(lps)
    rec["nll_last_half"] = -statistics.mean(lps[len(lps) // 2:])  # long-range context
    rec["prompt_logprobs"] = [round(x, 4) for x in lps] if args.keep_logprobs else None
    # quality: greedy continuation
    j = post(base, {"model": model, "prompt": ids, "max_tokens": args.greedy_tokens,
                    "temperature": 0.0, "return_token_ids": True})
    rec["greedy_tokens"] = j["choices"][0]["token_ids"]
    if not rec["greedy_tokens"] or len(rec["greedy_tokens"]) != j["usage"]["completion_tokens"]:
        raise ValueError("missing generated token IDs")
    rec["greedy_text"] = j["choices"][0]["text"]
    print(f"{rec['source']:<9} {len(ids):>6} tok  nll {rec['nll_mean']:.4f}", flush=True)


def speed(base, model, ids, rec, args):
    # cold prefill, then decode
    ttfts, tpots = [], []
    for _ in range(args.repeats):
        reset(base)
        t0 = time.time()
        post(base, {"model": model, "prompt": ids, "max_tokens": 1})
        ttfts.append(time.time() - t0)
        # decode: prompt now cached, so e2e - (cached-prefill time) ~ decode time
        t0 = time.time()
        post(base, {"model": model, "prompt": ids, "max_tokens": 1})
        t_hit = time.time() - t0
        t0 = time.time()
        post(base, {"model": model, "prompt": ids, "max_tokens": args.decode_tokens,
                    "min_tokens": args.decode_tokens, "ignore_eos": True})
        tpots.append((time.time() - t0 - t_hit) / (args.decode_tokens - 1))
    rec["cold_prefill_s"] = statistics.median(ttfts)
    rec["prefill_tok_per_s"] = len(ids) / rec["cold_prefill_s"]
    rec["decode_s_per_tok"] = statistics.median(tpots)
    print(f"{rec['source']:<9} {len(ids):>6} tok  prefill "
          f"{rec['cold_prefill_s']:.3f}s ({rec['prefill_tok_per_s']:.0f} tok/s)  "
          f"decode {1000 * rec['decode_s_per_tok']:.2f} ms/tok", flush=True)


def compare(dirs):
    """dirs: runs/kvdtype/<config>/ holding quality.json and/or speed.json; the first is the reference."""
    def load(d, name):
        try:
            return {r["session_id"]: r for r in json.load(open(f"{d}/{name}.json"))["prompts"]}
        except FileNotFoundError:
            return None
    ref = load(dirs[0], "quality")
    print(f"reference: {dirs[0]}")
    print(f"{'config':<32} {'n':>3} {'NLL':>7} {'dNLL':>8} {'dNLL 2nd half':>13} {'greedy match':>12} "
          f"{'exact':>5} {'cold prefill tok/s':>18} {'decode ms/tok':>13}")
    for d in dirs:
        q, sp = load(d, "quality"), load(d, "speed")
        cols = [f"{d.rstrip('/').split('/')[-1]:<32}"]
        if q and ref:
            rs = [r for k, r in q.items() if k in ref]
            dn = statistics.mean(r["nll_mean"] - ref[r["session_id"]]["nll_mean"] for r in rs)
            d2 = statistics.mean(r["nll_last_half"] - ref[r["session_id"]]["nll_last_half"] for r in rs)
            match, exact = [], 0
            for r in rs:
                a, b = r["greedy_tokens"], ref[r["session_id"]]["greedy_tokens"]
                k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                match.append(k / max(len(b), 1))
                exact += a == b
            cols.append(f"{len(rs):>3} {statistics.mean(r['nll_mean'] for r in rs):>7.4f} {dn:>+8.4f} "
                        f"{d2:>+13.4f} {statistics.mean(match):>12.1%} {exact:>2}/{len(rs):<2}")
        else:
            cols.append(" " * 53)
        if sp:
            cols.append(f"{statistics.mean(r['prefill_tok_per_s'] for r in sp.values()):>18.0f} "
                        f"{1000 * statistics.mean(r['decode_s_per_tok'] for r in sp.values()):>13.2f}")
        print(" ".join(cols))
    print("dNLL = mean per-token NLL minus the reference's (nats); perplexity ratio = exp(dNLL).")
    print("greedy match = share of the greedy continuation identical to the reference before the "
          "first differing token.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs="+", help="config dirs; the first is the reference")
    ap.add_argument("--trace", default="/data/traces/qwen3/sessions.jsonl.gz")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen3-4B")
    ap.add_argument("--sources", nargs="+", default=["swebench", "gaia"])
    ap.add_argument("--per-source", type=int, default=4)
    ap.add_argument("--target-len", type=int, default=30000)
    ap.add_argument("--greedy-tokens", type=int, default=256)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-logprobs", action="store_true")
    ap.add_argument("--phase", choices=["quality", "speed"])
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
    elif not (args.phase and args.out):
        ap.error("--phase and --out are required unless --compare")
    else:
        measure(args)


if __name__ == "__main__":
    main()
