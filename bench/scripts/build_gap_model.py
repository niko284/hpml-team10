"""Build a per-tool-kind latency model from the TraceLab coding-agent trace.

TraceLab (uw-syfi/TraceLab, release v0.0.1, CC BY 4.0) records real Claude Code /
Codex sessions. We keep Claude rows only: Codex splits long commands into
exec_command + repeated write_stdin polls, which do not map onto one tool call.
Latency = tool_internal_latency_ms when present, else tool_wall_latency_ms
(Claude Bash/Read/Edit/... only have wall latency, which may include a human
approving the command - see docs/DATA.md).

Output: JSON with, per kind, 1001 quantiles (q = 0, 0.001, ..., 1) in seconds.
replay.py samples from these by inverse CDF.

Usage:
  python -I scripts/build_gap_model.py --trace data/tracelab/syfi_coding_trace.jsonl.gz \
      --out data/gap_models/tracelab_claude_v0.0.1.json
"""

import argparse
import gzip
import hashlib
import json
import os

# TraceLab tool name -> kind used by replay.py's mapping of trace tools.
KINDS = {"Bash": "shell", "Read": "read", "Edit": "edit", "Write": "write",
         "Grep": "search", "Glob": "search", "WebFetch": "web", "WebSearch": "web_search"}
N_QUANTILES = 1001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = {k: [] for k in set(KINDS.values())}
    with gzip.open(args.trace, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["provider"] != "claude":
                continue
            for t in r.get("tools") or []:
                kind = KINDS.get(t["tool_name"])
                ms = t["tool_internal_latency_ms"]
                if ms is None:
                    ms = t["tool_wall_latency_ms"]
                if kind and ms is not None and ms >= 0:
                    samples[kind].append(ms / 1000)

    sha = hashlib.sha256(open(args.trace, "rb").read()).hexdigest()
    model = {"source": "uw-syfi/TraceLab v0.0.1 syfi_coding_trace.jsonl.gz (CC BY 4.0)",
             "source_sha256": sha, "provider": "claude", "tool_name_to_kind": KINDS,
             "latency": "tool_internal_latency_ms if present else tool_wall_latency_ms",
             "kinds": {}}
    for kind, xs in sorted(samples.items()):
        xs.sort()
        qs = [xs[round(i * (len(xs) - 1) / (N_QUANTILES - 1))] for i in range(N_QUANTILES)]
        model["kinds"][kind] = {"n": len(xs), "p50": qs[500], "p90": qs[900], "p99": qs[990],
                                "share_over_2s": sum(x > 2 for x in xs) / len(xs),
                                "quantiles": [round(q, 4) for q in qs]}
        print(f"{kind:10s} n={len(xs):6d} p50={qs[500]:7.2f}s p90={qs[900]:7.2f}s "
              f"p99={qs[990]:8.1f}s >2s={model['kinds'][kind]['share_over_2s']:.0%}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(model, open(args.out, "w"))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
