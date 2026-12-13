"""Reload-cost table f(L, B) for the cost-based TTL (patches/continuum-ttl-optimizer.patch), built
from a fitted timing model, and a check of the two effects it is meant to capture.

f(L, B) = seconds of delay a reload (re-prefill) of L tokens causes while B requests decode:
  the agent's own wait   sum over its prefill steps of the step time, plus
  interference           B x the time those steps add to each decoding request's step.
The prefill is chunked as vLLM does: each step schedules the B decodes first (one token each) and
fills the rest of max_num_batched_tokens with the prefill. Step times come from the timing model's
execute-time fit, so the accelerator's padding rule (CUDA graphs, TPU token / request buckets) is
in the table. f(L, 0) is the paper's Prefill-Reload(L).

  python -I scripts/sim/cost_table.py --timing-model data/sim/timing_rtx5080.json \
      --out data/sim/cost_table_rtx5080.json

The report printed at the end checks for the two effects the table is meant to capture:
  interference  f(L, B) / f(L, 0) at a few L and B
  bucket jumps  steps in f along B (at fixed L) and along L (at fixed B) more than JUMP x the
                typical step, i.e. discontinuities from padding
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timing import TimingModel  # noqa: E402

JUMP = 3.0


def reload_cost(tm, L, B, budget, dec_ctx):
    """f(L, B) in seconds, see the module docstring."""
    decodes = [(1, dec_ctx, dec_ctx + 1)] * B
    base = tm.exec_time(decodes) if B else 0.0
    own = interference = 0.0
    done = 0
    while done < L:
        chunk = min(L - done, budget - B)
        step = tm.exec_time(decodes + [(chunk, done, L)])
        own += step
        interference += B * (step - base)
        done += chunk
    return own + interference


def jumps(values, xs):
    """(x, step, typical step) where values[i] - values[i-1] exceeds JUMP x the median |step|."""
    d = [values[i] - values[i - 1] for i in range(1, len(values))]
    typ = statistics.median(abs(x) for x in d) or 1e-12
    return [(xs[i + 1], d[i], typ) for i in range(len(d)) if abs(d[i]) > JUMP * typ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--timing-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--l-step", type=int, default=128, help="table row spacing in tokens")
    ap.add_argument("--b-max", type=int, default=64)
    ap.add_argument("--decode-context", type=int, default=8192,
                    help="context of each decoding request (only shifts the step time; the "
                         "interference term is a difference and does not depend on it)")
    args = ap.parse_args()

    tm = TimingModel(args.timing_model)
    Ls = list(range(args.l_step, args.max_len + 1, args.l_step))
    Bs = list(range(args.b_max + 1))
    budget = args.max_num_batched_tokens
    cost = [[reload_cost(tm, L, b, budget, args.decode_context) for b in Bs] for L in Ls]
    table = {"L": Ls, "B": Bs, "cost": [[round(x, 6) for x in row] for row in cost],
             "meta": {"timing_model": args.timing_model, "padding": tm.padding.spec,
                      "max_num_batched_tokens": budget, "decode_context": args.decode_context,
                      "units": "seconds", "built_by": "scripts/sim/cost_table.py"}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(table, open(args.out, "w"))

    row = {L: i for i, L in enumerate(Ls)}
    print(f"{args.out}: {len(Ls)} x {len(Bs)} (L up to {Ls[-1]}, B up to {Bs[-1]}), "
          f"padding {tm.padding.kind}")
    print("\ninterference: f(L, B) / f(L, 0)")
    show_b = [b for b in (1, 4, 8, 9, 16, 17, 32) if b <= args.b_max]
    print(f"  {'L':>6s} {'f(L,0) s':>9s} " + " ".join(f"{'B=' + str(b):>6s}" for b in show_b))
    for L in (1024, 4096, 8192, 16384, 32768):
        if L in row:
            c = cost[row[L]]
            print(f"  {L:6d} {c[0]:9.3f} " + " ".join(f"{c[b] / c[0]:6.1f}" for b in show_b))
    print(f"\nbucket jumps (steps > {JUMP:g}x the median step)")
    for L in (1024, 8192, 32768):
        if L in row:
            j = jumps(cost[row[L]], Bs)
            print(f"  along B at L={L}: " + (", ".join(f"B={b} {d * 1e3:+.1f} ms (typ {t * 1e3:.1f})"
                                                       for b, d, t in j[:8]) or "none"))
    for b in (0, 8, 16):
        if b <= args.b_max:
            j = jumps([cost[i][b] for i in range(len(Ls))], Ls)
            print(f"  along L at B={b}: {len(j)} jumps" + (
                ", e.g. " + ", ".join(f"L={L} {d * 1e3:+.1f} ms (typ {t * 1e3:.1f})"
                                      for L, d, t in j[:4]) if j else ""))


if __name__ == "__main__":
    main()
