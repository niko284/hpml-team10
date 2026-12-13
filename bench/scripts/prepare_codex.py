"""Convert the Codex SWE-bench Pro traces (HF dataset Inferact/codex_swebenchpro_traces) into a
pre-tokenized replay file in the same format as prepare_traces.py (source "codex").

Each trace is a ShareGPT conversation [human, gpt, human, gpt, ...]: the first human message is
Codex's system prompt and task, every later one holds the results of the tools the previous gpt
message called, and the gpt messages are lorem-ipsum placeholders of the original length. LLM call
i is the conversation up to gpt message i, so for every call we record:

  output_length  tokens of gpt message i (the placeholder, under this tokenizer)
  tool           the tool called after call i, keyed like Continuum's parser: a shell command's
                 first word (after VAR=value assignments, without its path), apply_patch,
                 update_plan ("Plan updated", no tool runs), write_stdin, exec_command (failed)
  pre_gap        for call i+1: the recorded tool time of human message i+1, the largest
                 "Wall time" of its commands (several commands in one message are Codex's
                 parallel tool calls) or apply_patch's duration_seconds; 0 if none is recorded.
                 This is tool time only: the trace's inter-call delay also holds model time,
                 which the replay produces itself.
  prompt_len, prefix_len, new_ids   as in prepare_traces.py

Calls past --max-prompt tokens are dropped (replay.py truncates at its --max-context anyway, and
re-tokenizing 100k+ token prompts per call is slow).

Usage:
  python -I scripts/prepare_codex.py --data data/codex-swebenchpro/codex_swebenchpro.json \
      --tokenizer Qwen/Qwen3-4B --out data/processed/qwen3/codex.jsonl.gz
"""

import argparse
import gzip
import json
import os
import re
from multiprocessing import Pool

_tok = None
WALL = re.compile(r"^Wall time: ([0-9.]+) seconds", re.M)
COMMAND = re.compile(r"^Command: /bin/bash -lc (.*)$", re.M)


def _init(tokenizer_name):
    global _tok
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(tokenizer_name)


def command_word(cmd):
    """First word of a shell command line: skips VAR=value assignments and quotes, drops the path."""
    for w in cmd.strip().strip("'\"").split():
        w = w.strip("'\"()")
        if not w or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", w):
            continue
        return os.path.basename(w) or w
    return "exec_command"


def tool_result(msg):
    """(tool name, recorded tool seconds) of a human message holding tool results."""
    cmds = COMMAND.findall(msg)
    if cmds:
        walls = [float(w) for w in WALL.findall(msg)]
        return command_word(cmds[0]), max(walls) if walls else 0.0
    if msg.startswith('{"output":'):
        try:
            secs = json.loads(msg)["metadata"]["duration_seconds"]
        except (json.JSONDecodeError, KeyError, TypeError):
            m = re.search(r'"duration_seconds":([0-9.]+)', msg)
            secs = float(m.group(1)) if m else 0.0
        return "apply_patch", float(secs)
    if msg.startswith("apply_patch verification failed"):
        return "apply_patch", 0.0
    if msg.startswith("Plan updated"):
        return "update_plan", 0.0
    if msg.startswith("write_stdin"):
        return "write_stdin", 0.0
    return "exec_command", 0.0


def process_session(args):
    idx, conv, max_prompt = args
    assert all(m["from"] == ("human", "gpt")[i % 2] for i, m in enumerate(conv)), idx
    msgs, turns, prev = [], [], []
    for i in range(0, len(conv), 2):
        msgs.append({"role": "user", "content": conv[i]["value"]})
        ids = _tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False, return_dict=False)
        out_len = len(_tok.encode(conv[i + 1]["value"], add_special_tokens=False))
        if len(ids) + out_len > max_prompt:
            break
        p, lim = 0, min(len(ids), len(prev))
        while p < lim and ids[p] == prev[p]:
            p += 1
        gap = 0.0
        if i > 0:
            turns[-1]["tool"], gap = tool_result(conv[i]["value"])
        turns.append({"pre_gap": gap, "output_length": max(out_len, 1), "prompt_len": len(ids),
                      "prefix_len": p, "tool": None, "new_ids": ids[p:]})
        msgs.append({"role": "assistant", "content": conv[i + 1]["value"]})
        prev = ids
    # the call after the last kept one, if any, names the last kept call's tool
    if turns and 2 * len(turns) < len(conv):
        turns[-1]["tool"] = tool_result(conv[2 * len(turns)]["value"])[0]
    return {"session_id": f"codex__{idx:03d}", "source": "codex", "model": "codex",
            "calls_in_trace": len(conv) // 2, "msg_prefix_violations": 0, "turns": turns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="codex_swebenchpro.json")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-prompt", type=int, default=65536,
                    help="drop calls with prompt + output above this many tokens")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="only the first N sessions")
    args = ap.parse_args()

    data = json.load(open(args.data))
    if args.limit:
        data = data[: args.limit]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    jobs = [(i, s["conversations"], args.max_prompt) for i, s in enumerate(data)]
    n = 0
    with Pool(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool, \
            gzip.open(args.out, "wt") as f:
        for s in pool.imap(process_session, jobs, chunksize=1):
            f.write(json.dumps(s) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"{n} sessions", flush=True)
    print(f"done: {n} sessions -> {args.out}")


if __name__ == "__main__":
    main()
