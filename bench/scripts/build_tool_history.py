"""Build a warm tool-latency history for Continuum's estimator (steady state instead of cold start).

The paper's cost-based TTL only leaves its cold-start default for a tool after K (= 100) observed
calls; a single replay (~500 turns over dozens of tool names) never gets there, so we seed the
estimator with history from the sessions the measured replay does NOT use -- a long-running
deployment that has already seen other agents. No measured gap leaks into the history.

Selection mirrors replay.py exactly (same filters and shuffle): the measured set is the first
--num-sessions after shuffling with --seed; the history comes from all remaining sessions.
Durations are the gaps that follow each tool call: the trace's recorded gaps (--gap-model trace)
or TraceLab-resampled gaps (--gap-model <json>, with a --gap-seed different from the experiment's
so values are fresh draws from the same distribution). Keys are the trace's tool names, as
Continuum keys them (bash first word, str_replace_editor:<cmd>, ...).

Output: {"tools": {name: [seconds, ...]}, "meta": {...}} for additional_config continuum.history.

  python3 scripts/build_tool_history.py --trace <sessions.jsonl.gz> --out data/tool_history/trace.json
  python3 scripts/build_tool_history.py --trace <...> --gap-model data/gap_models/tracelab_claude_v0.0.1.json \
      --gap-seed 1 --gap-cap 60 --out data/tool_history/tracelab_cap60.json
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay  # noqa: E402  (same session loading / gap resampling as the experiments)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="swebench")
    ap.add_argument("--num-sessions", type=int, default=48, help="measured sessions to exclude")
    ap.add_argument("--seed", type=int, default=0, help="the experiment's session-selection seed")
    ap.add_argument("--min-turns", type=int, default=5)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--gap-model", default="trace")
    ap.add_argument("--gap-seed", type=int, default=1)
    ap.add_argument("--gap-cap", type=float, default=None)
    ap.add_argument("--max-per-tool", type=int, default=2000, help="keep at most this many per tool")
    args = ap.parse_args()

    sessions = replay.load_sessions(args.trace, args.source, args.max_context, None, args.min_turns)
    random.Random(args.seed).shuffle(sessions)
    measured, history = sessions[: args.num_sessions], sessions[args.num_sessions:]
    if args.gap_model != "trace":
        replay.resample_gaps(history, json.load(open(args.gap_model)), args.gap_seed, args.gap_cap)

    tools = {}
    for s in history:
        for i in range(1, len(s["turns"])):
            tool = s["turns"][i - 1]["tool"]
            if tool is None:
                continue  # no tool call: Continuum does not pin these
            tools.setdefault(tool, []).append(round(s["turns"][i]["pre_gap"], 4))
    rng = random.Random(args.gap_seed)
    for name, xs in tools.items():
        if len(xs) > args.max_per_tool:
            tools[name] = rng.sample(xs, args.max_per_tool)

    counts = sorted(((len(v), k) for k, v in tools.items()), reverse=True)
    meta = {"trace": os.path.basename(args.trace), "source": args.source, "gap_model": args.gap_model,
            "gap_seed": args.gap_seed if args.gap_model != "trace" else None, "gap_cap": args.gap_cap,
            "excluded_measured_sessions": [s["session_id"] for s in measured],
            "history_sessions": len(history), "samples": sum(len(v) for v in tools.values()),
            "tools": len(tools), "tools_with_100plus": sum(1 for n, _ in counts if n >= 100)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"tools": tools, "meta": meta}, open(args.out, "w"))
    print(f"{args.out}: {meta['samples']} samples from {meta['history_sessions']} sessions, "
          f"{meta['tools']} tools ({meta['tools_with_100plus']} with >= 100); top: "
          + ", ".join(f"{k} {n}" for n, k in counts[:8]))


if __name__ == "__main__":
    main()
