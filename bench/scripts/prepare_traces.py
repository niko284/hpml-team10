"""Convert LMCache Agentic Traces into a pre-tokenized replay file.

For every session and turn we record:
  pre_gap        seconds between the previous response finishing and this request
  output_length  completion tokens the original agent produced
  prompt_len     prompt tokens under this model's chat template
  prefix_len     tokens shared with the previous turn's prompt (upper bound on reuse)
  tool           tool the agent called after this turn (Continuum's TTL key), or None
  new_ids        prompt[prefix_len:]  (prompt_N = prompt_{N-1}[:prefix_len] + new_ids)

Pre-tokenizing means GPU and TPU runs receive byte-identical prompts.

Usage:
  python -I scripts/prepare_traces.py --data-dir data/lmcache-agentic-traces/data \
      --tokenizer Qwen/Qwen3-4B --out data/processed/qwen3/sessions.jsonl.gz
"""

import argparse
import glob
import gzip
import json
import os
import re
from multiprocessing import Pool

import pyarrow.parquet as pq

_tok = None
BASH_TOOLS = {"execute_bash", "bash", "run_bash", "shell"}


def _init(tokenizer_name):
    global _tok
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(tokenizer_name)


def to_plain(msg):
    """pyarrow struct -> OpenAI-format dict without null fields."""
    out = {"role": msg["role"], "content": msg["content"] or ""}
    if msg.get("tool_calls") is not None and len(msg["tool_calls"]):
        out["tool_calls"] = [
            {"id": tc["id"], "type": tc["type"],
             "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
            for tc in msg["tool_calls"]
        ]
    for k in ("tool_call_id", "name"):
        if msg.get(k):
            out[k] = msg[k]
    return out


def tool_name(msg):
    """Name of the first tool call in an assistant message, keyed like
    Continuum's parser: bash commands by their first word, other tools by
    name (plus sub-command, e.g. str_replace_editor:view)."""
    if msg.get("tool_calls"):
        fn = msg["tool_calls"][0]["function"]["name"]
        try:
            cmd = json.loads(msg["tool_calls"][0]["function"]["arguments"]).get("command")
        except (json.JSONDecodeError, AttributeError):
            cmd = None
    else:
        m = re.search(r"<function=([\w.-]+)>", msg["content"])
        if not m:
            return None
        fn = m.group(1)
        c = re.search(r"<parameter=command>\s*(.*?)</parameter>", msg["content"][m.end():], re.S)
        cmd = c.group(1) if c else None
    if isinstance(cmd, str) and cmd.split():
        return cmd.split()[0] if fn in BASH_TOOLS else f"{fn}:{cmd.split()[0]}"
    return fn


def process_session(args):
    sid, model, rows = args  # rows: list of (input_msgs, pre_gap, output_length)
    inputs = [[to_plain(m) for m in r[0]] for r in rows]
    msg_prefix_violations = sum(
        inputs[i][: len(inputs[i - 1])] != inputs[i - 1] for i in range(1, len(inputs)))
    turns, prev = [], []
    for i, (msgs, (_, pre_gap, out_len)) in enumerate(zip(inputs, rows)):
        # return_dict=False: transformers >= 5 returns a BatchEncoding by default.
        ids = _tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False, return_dict=False)
        p = 0
        lim = min(len(ids), len(prev))
        while p < lim and ids[p] == prev[p]:
            p += 1
        nxt = None
        if i + 1 < len(inputs):
            new_msgs = inputs[i + 1][len(msgs):]
            nxt = next((tool_name(m) for m in new_msgs if m["role"] == "assistant"), None)
        turns.append({"pre_gap": float(pre_gap), "output_length": int(out_len),
                      "prompt_len": len(ids), "prefix_len": p, "tool": nxt, "new_ids": ids[p:]})
        prev = ids
    return {"session_id": sid, "source": sid.split("__")[0], "model": model,
            "msg_prefix_violations": msg_prefix_violations, "turns": turns}


def iter_sessions(files):
    """Yield (session_id, model, rows) in file order; sessions are contiguous
    but a few straddle shard boundaries, so carry the open session over."""
    cur_sid, cur_model, cur_rows = None, None, []
    for fn in files:
        pf = pq.ParquetFile(fn)
        for batch in pf.iter_batches(batch_size=256):
            for r in batch.to_pylist():
                if r["session_id"] != cur_sid:
                    if cur_rows:
                        yield cur_sid, cur_model, cur_rows
                    cur_sid, cur_model, cur_rows = r["session_id"], r["model"], []
                cur_rows.append((r["input"], r["pre_gap"], r["output_length"]))
    if cur_rows:
        yield cur_sid, cur_model, cur_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="only the first N sessions")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    gen = iter_sessions(files)
    if args.limit:
        gen = (s for i, s in zip(range(args.limit), gen))
    n = viol = 0
    with Pool(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool, \
            gzip.open(args.out, "wt") as f:
        for s in pool.imap(process_session, gen, chunksize=1):
            f.write(json.dumps(s) + "\n")
            n += 1
            viol += s["msg_prefix_violations"] > 0
            if n % 50 == 0:
                print(f"{n} sessions", flush=True)
    print(f"done: {n} sessions -> {args.out}; sessions with message-prefix violations: {viol}")


if __name__ == "__main__":
    main()
