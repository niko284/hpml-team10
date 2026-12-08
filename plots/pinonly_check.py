"""Why pin only (Continuum pins, stock FCFS queue) loses to LRU: per-request queue wait, pin hold
times (pin -> unpin) and recomputed prompt tokens, from replay/ and scheduler_timestamps.

    python plots/pinonly_check.py [RESULTS_DIR/runs]     # default: results/runs

Needs the raw files (requests.jsonl, sessions.jsonl, scheduler_timestamps), which are git-ignored:
fetch the sweeps from gs://hpml-team10/results/runs first. See bench/EXPERIMENTS.md, steps 2-3.
"""
import json, os, statistics as st, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "runs")
RUNS = {
    "LRU": "v5e_noise_r1/baseline_c16",
    "TTL0 (queue only)": "v5e_final_r1_B/continuum-ttl0_c16",
    "pin only (2 s, FCFS)": "v5e_final_r1_B/continuum-pinonly_c16",
    "2 s TTL (pins+queue)": "v5e_noise_r1/continuum_c16",
    "cost": "v5e_noise_r1/continuum-cost_c16",
}
CAP = 50912


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


for name, rel in RUNS.items():
    d = os.path.join(R, rel)
    reqs = [json.loads(l) for l in open(os.path.join(d, "replay", "requests.jsonl"))]
    sess = [json.loads(l) for l in open(os.path.join(d, "replay", "sessions.jsonl"))]
    s = json.load(open(os.path.join(d, "replay", "summary.json")))
    recompute = sum(r["prompt_tokens"] - r["cached_tokens"] for r in reqs)
    print(f"== {name}: JCT {s['jct_mean']:.1f}  svc {st.mean(x['service_time'] for x in sess):.1f}  "
          f"gap {st.mean(x['gap_time'] for x in sess):.1f}  TTFT mean {st.mean(r['ttft'] for r in reqs):.2f} "
          f"p90 {pct([r['ttft'] for r in reqs], .9):.2f}  recomputed prompt tokens {recompute/1e6:.2f}M  "
          f"e2e-ttft (decode) mean {st.mean(r['e2e']-r['ttft'] for r in reqs):.2f}")
    tlp = os.path.join(d, "scheduler_timestamps")
    if not os.path.exists(tlp) or os.path.getsize(tlp) == 0:
        continue
    tl = json.load(open(tlp))
    waits, waits_pinned, waits_unpinned, holds, held_after_return, pin_tok_s = [], [], [], [], [], 0.0
    t0, t1 = float("inf"), 0.0
    for job, evs in tl.items():
        if job == "warmup":
            continue
        pin = None  # (pinned_time, prompt tokens)
        arrival, last_prompt, pinned_at_arrival = None, 0, False
        for e in evs:
            if "Request_arrival_time" in e:
                arrival = e["Request_arrival_time"]
                pinned_at_arrival = pin is not None
                t0 = min(t0, arrival)
                if pin is not None:
                    pin = (*pin, arrival)  # remember when the next turn came back
            elif "waiting_to_running" in e and arrival is not None:
                w = e["waiting_to_running"] - arrival
                waits.append(w)
                (waits_pinned if pinned_at_arrival else waits_unpinned).append(w)
                last_prompt = e["prompt_length"]
                arrival = None
            elif "pinned_time" in e:
                pin = (e["pinned_time"], last_prompt)
            elif "unpinned_time" in e and pin is not None:
                h = e["unpinned_time"] - pin[0]
                holds.append(h)
                pin_tok_s += h * pin[1]
                if len(pin) == 3:
                    held_after_return.append(e["unpinned_time"] - pin[2])
                pin = None
                t1 = max(t1, e["unpinned_time"])
            if "Request_departure_time" in e:
                t1 = max(t1, e["Request_departure_time"])
    dur = t1 - t0
    print(f"   queue wait: mean {st.mean(waits):.2f} p90 {pct(waits,.9):.2f}  "
          f"| returning to a pin: n={len(waits_pinned)} mean {st.mean(waits_pinned) if waits_pinned else 0:.2f}  "
          f"| others: mean {st.mean(waits_unpinned):.2f}")
    if holds:
        print(f"   pin hold (pin->unpin): mean {st.mean(holds):.2f} p90 {pct(holds,.9):.2f} max {max(holds):.2f}; "
              f"held after the next turn arrived: n={len(held_after_return)} mean "
              f"{st.mean(held_after_return) if held_after_return else 0:.2f} max "
              f"{max(held_after_return) if held_after_return else 0:.2f}; "
              f"avg KV pinned {pin_tok_s/dur:.0f} tokens = {100*pin_tok_s/dur/CAP:.1f}% of cache")
