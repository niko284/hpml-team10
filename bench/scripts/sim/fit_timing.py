"""Fit the simulator's timing model (scripts/sim/timing.py) from calibration runs.

Each run dir (scripts/calibrate.sh) holds engine_steps.jsonl (patches/continuum-step-log.patch)
and replay/requests.jsonl. Joins them and fits, by least squares:
  exec    tx - ts            per step, one coefficient set per padding regime (timing.Padding):
                             GPU: CUDA-graph (<= 512 tokens) and eager batches; TPU: one ("xla")
  sched   ts - t0            per step
  update  tu - tx            per step
  gap     next t0 - tu       between back-to-back steps (engine busy)
  in      client send -> engine has the request (frontend: arr - send; plus Request setup /
          block hashing, measured as add - arr on requests that reached an idle engine)
  first   engine step end (tu) emitting the first token -> client receives it
  last    engine step end emitting the last token -> client receives it
Prints a fit report (incl. leave-one-run-out error of each run's total step time) and writes the
model JSON.

  python -I scripts/sim/fit_timing.py runs/calib/* --out data/sim/timing_rtx5080.json
  python -I scripts/sim/fit_timing.py runs/tpu_calib/* --padding tpu --block-size 16 \
      --max-num-batched-tokens 2048 --max-num-seqs 256 --out data/sim/timing_tpu_v5e.json
"""

import argparse
import bisect
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timing import (EXEC_FEATURES, GAP_FEATURES, SCHED_FEATURES, UPDATE_FEATURES,  # noqa: E402
                    CUDA_GRAPH, Padding, exec_features, gap_features, sched_features,
                    tpu_padding_spec, update_features)

BS = 32            # KV block size (--block-size); feeds the new_prompt_kblocks feature
PAD = CUDA_GRAPH   # padding rule (--padding)


def load_run(d):
    adds, steps = {}, []
    with open(os.path.join(d, "engine_steps.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # a line cut off by an unclean stop
                continue
            if "add" in r:
                adds[r["i"]] = r
            else:
                steps.append(r)
    warm = {i for i, a in adds.items() if a["job"] == "warmup"}
    first_real = min(a["add"] for i, a in adds.items() if i not in warm)
    steps = [s for s in steps if s["t0"] >= first_real - 1e-3 and not any(e[3] in warm for e in s["r"])]
    reqs = [json.loads(l) for l in open(os.path.join(d, "replay", "requests.jsonl"))]
    return {"name": os.path.basename(d.rstrip("/")), "adds": adds, "warm": warm, "steps": steps,
            "reqs": [r for r in reqs if "error" not in r]}


def step_rows(run):
    """Per-step feature rows for exec / sched / update / gap."""
    adds, steps = run["adds"], run["steps"]
    add_times = sorted((a["add"], i) for i, a in adds.items() if i not in run["warm"])
    add_t = [t for t, _ in add_times]
    seen = set()
    rows = []
    prev = None
    for k, s in enumerate(steps):
        batch = [(n, c, nt) for n, c, nt, _ in s["r"]]
        new_blocks = 0
        n_fin = 0
        for n, c, nt, i in s["r"]:
            if i not in seen:
                seen.add(i)
                new_blocks += nt // BS
            a = adds.get(i)
            if a and c + n >= nt and (nt - a["p"]) + 1 >= a["max"]:
                n_fin += 1
        # requests added since the previous step ended (processed before this schedule())
        lo = bisect.bisect_right(add_t, prev["tu"]) if prev else 0
        hi = bisect.bisect_right(add_t, s["t0"])
        added = [adds[i] for _, i in add_times[lo:hi]]
        wait_before = (prev["wait"] if prev else 0) + len(added)
        pin_before = prev["pin"] if prev else 0
        row = {"batch": batch, "exec": s["tx"] - s["ts"], "sched": s["ts"] - s["t0"],
               "update": s["tu"] - s["tx"], "n": len(batch), "fin": n_fin,
               "wait": wait_before, "pin": pin_before, "new_blocks": new_blocks}
        if k + 1 < len(steps) and (s["run"] + s["wait"] > 0 or n_fin):
            nxt = steps[k + 1]
            lo2 = bisect.bisect_right(add_t, s["tu"])
            hi2 = bisect.bisect_right(add_t, nxt["t0"])
            ad = [adds[i] for _, i in add_times[lo2:hi2]]
            row["gap"] = nxt["t0"] - s["tu"]
            row["gap_x"] = gap_features(len(ad), sum(a["p"] for a in ad))
        rows.append(row)
        prev = s
    return rows


def request_rows(run):
    """Join client requests with engine adds and the steps that emitted their first/last token."""
    adds, steps = run["adds"], run["steps"]
    first_tu, last_tu = {}, {}
    for s in steps:
        for n, c, nt, i in s["r"]:
            a = adds.get(i)
            if a is None or c + n < nt:
                continue
            first_tu.setdefault(i, s["tu"])
            if (nt - a["p"]) + 1 >= a["max"]:
                last_tu[i] = s["tu"]
    by_job = {}
    for i, a in sorted(adds.items()):
        if i not in run["warm"]:
            by_job.setdefault(a["job"], []).append(i)
    step_t0 = [s["t0"] for s in steps]
    out = []
    for r in run["reqs"]:
        ids = by_job.get(r["job_id"], [])
        if r["turn"] >= len(ids):
            continue
        i = ids[r["turn"]]
        a = adds[i]
        if a["p"] != r["prompt_tokens"] or i not in first_tu or i not in last_tu:
            continue
        # was a step running when the request reached the engine? (else: idle engine, add - arr
        # is pure request setup + hashing)
        k = bisect.bisect_right(step_t0, a["arr"]) - 1
        idle = k < 0 or steps[k]["tu"] < a["arr"]
        out.append({"p": r["prompt_tokens"], "fe_in": a["arr"] - r["send"], "setup": a["add"] - a["arr"],
                    "idle": idle, "first": r["send"] + r["ttft"] - first_tu[i] if r["ttft"] else None,
                    "last": r["send"] + r["e2e"] - last_tu[i]})
    return out


def lstsq(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def r2(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    return 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def fit_exec(rows):
    out = {}
    for regime in PAD.regimes:
        X, y = [], []
        for r in rows:
            reg, x = exec_features(r["batch"], PAD)
            if reg == regime and r["batch"]:
                X.append(x)
                y.append(r["exec"])
        out[regime] = lstsq(X, y).tolist() if X else [0.0] * len(EXEC_FEATURES)
    return out


def pred_exec(model, batch):
    reg, x = exec_features(batch, PAD)
    return max(0.0, float(np.dot(model[reg], x)))


def fit(runs):
    rows = [r for run in runs for r in run["steps_rows"]]
    rq = [q for run in runs for q in run["req_rows"]]
    ex = fit_exec(rows)
    sch = lstsq([sched_features(r["n"], r["wait"], r["pin"], r["new_blocks"]) for r in rows],
                [r["sched"] for r in rows]).tolist()
    upd = lstsq([update_features(r["n"], r["fin"]) for r in rows], [r["update"] for r in rows]).tolist()
    g = [r for r in rows if "gap" in r and r["gap"] < 0.05]
    gap = lstsq([r["gap_x"] for r in g], [r["gap"] for r in g]).tolist()

    def lin(xs, ys):
        a = lstsq([[1.0, x / 1e4] for x in xs], ys)
        return [float(a[0]), float(a[1])]
    fe_in = lin([q["p"] for q in rq], [q["fe_in"] for q in rq])
    idle = [q for q in rq if q["idle"]]
    setup = lin([q["p"] for q in idle], [q["setup"] for q in idle]) if len(idle) > 5 else [0.0, 0.0]
    first = lin([q["p"] for q in rq if q["first"] is not None], [q["first"] for q in rq if q["first"] is not None])
    last = lin([q["p"] for q in rq], [q["last"] for q in rq])
    return {"exec": ex, "sched": sch, "update": upd, "gap": gap,
            "frontend": {"in": [fe_in[0] + setup[0], fe_in[1] + setup[1]], "first": first, "last": last},
            "_parts": {"frontend_in": fe_in, "setup_idle_engine": setup, "n_idle_adds": len(idle)}}


def report(model, runs, label):
    lines = [f"### {label}"]
    for run in runs:
        rows = run["steps_rows"]
        act = [r["exec"] for r in rows if r["batch"]]
        pre = [pred_exec(model["exec"], r["batch"]) for r in rows if r["batch"]]
        tot_a = sum(r["exec"] + r["sched"] + r["update"] + r.get("gap", 0) for r in rows)
        tot_p = sum(pred_exec(model["exec"], r["batch"]) if r["batch"] else 0 for r in rows) + \
            sum(max(0, float(np.dot(model["sched"], sched_features(r["n"], r["wait"], r["pin"], r["new_blocks"]))))
                + max(0, float(np.dot(model["update"], update_features(r["n"], r["fin"]))))
                + (max(0, float(np.dot(model["gap"], r["gap_x"]))) if "gap" in r else 0) for r in rows)
        regs = [exec_features(r["batch"], PAD)[0] for r in rows if r["batch"]]

        def mape(pairs):
            return statistics.mean(abs(p - a) / a for a, p in pairs) if pairs else float("nan")
        per = ", ".join(f"{g} {mape(pp):.1%} (n={len(pp)})" for g in PAD.regimes
                        for pp in [[(a, p) for reg, a, p in zip(regs, act, pre) if reg == g]])
        lines.append(
            f"- {run['name']}: {len(rows)} steps; exec R² {r2(act, pre):.3f}; per-step |err| {per}; "
            f"busy time actual {tot_a:.1f} s vs model {tot_p:.1f} s ({tot_p / tot_a - 1:+.2%})")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--padding", default="cuda_graph", choices=["cuda_graph", "tpu"],
                    help="accelerator's batch padding rule (scripts/sim/timing.py: Padding)")
    ap.add_argument("--block-size", type=int, default=32, help="server KV block size (TPU: 16)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048, help="tpu: server step budget")
    ap.add_argument("--max-num-seqs", type=int, default=256, help="tpu: server max_num_seqs")
    ap.add_argument("--bucket-padding-gap", type=int, default=0, help="tpu: VLLM_TPU_BUCKET_PADDING_GAP")
    ap.add_argument("--capture-sizes", type=int, nargs="+", help="CUDA graph sizes recorded by the server")
    args = ap.parse_args()
    global BS, PAD
    BS = args.block_size
    spec = None
    if args.padding == "tpu":
        spec = tpu_padding_spec(args.max_num_batched_tokens, args.max_num_seqs,
                                args.bucket_padding_gap)
        print("TPU token buckets:", spec["token_buckets"])
    elif args.capture_sizes:
        spec = dict(kind="cuda_graph", capture_sizes=args.capture_sizes)
    PAD = Padding(spec)
    runs = [load_run(d) for d in args.runs]
    for run in runs:
        run["steps_rows"] = step_rows(run)
        run["req_rows"] = request_rows(run)
        if not run["req_rows"] or len(run["req_rows"]) != len(run["reqs"]):
            raise ValueError("incomplete client to engine join for " + run["name"])
        print(f"{run['name']}: {len(run['steps'])} steps, {len(run['req_rows'])} joined requests")

    model = fit(runs)
    lines = report(model, runs, "In-sample (fit on all calibration runs)")
    if len(runs) > 1:
        for k, held in enumerate(runs):
            m = fit([r for j, r in enumerate(runs) if j != k])
            lines += report(m, [held], f"Leave-one-run-out: fit without {held['name']}, test on it")
    rq = [q for run in runs for q in run["req_rows"]]

    def q(xs, p):
        xs = sorted(xs)
        return xs[int(p * (len(xs) - 1))]
    for key in ("fe_in", "first", "last"):
        xs = [r[key] for r in rq if r[key] is not None]
        lines.append(f"- frontend {key}: median {q(xs, .5) * 1e3:.1f} ms, p90 {q(xs, .9) * 1e3:.1f} ms")
    print("\n".join(lines))
    meta = {"calibration_runs": [os.path.normpath(d) for d in args.runs],
            "features": {"exec": EXEC_FEATURES, "sched": SCHED_FEATURES, "update": UPDATE_FEATURES,
                         "gap": GAP_FEATURES, "frontend": ["const_s", "per_10k_prompt_tokens_s"]},
            "units": "seconds", "fit_report": lines, **model.pop("_parts")}
    if spec:
        meta["block_size"] = BS
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = {"meta": meta, **model}
    if spec:
        out["padding"] = spec   # absent = cuda_graph, so the RTX 5080 model file stays unchanged
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
