"""Step 1 sanity checks on finished runs (Continuum timelines, server logs, replay summaries).

    python plots/sanity_check.py [RESULTS_DIR]     # default: results/  (run plots/fetch_results.sh first)

Per run under RESULTS_DIR/runs/<sweep>/<run>/:
  1. Pins happen: pin / no-pin decisions by ttl_source. Many `no_tool` decisions would mean the replayer
     is not sending this_func_call; `default` / `global` are cold-start fallbacks, not the cost model.
  2. TTL decisions: median / p90 / max TTL of pinned decisions, and how many pins the agent's return
     beat (the next turn arrived before the unpin) vs. expired.
  3. Memory comes back: pins still open when the job's timeline ends, and KV usage read from /metrics
     after the last turn plus a settle wait (summary kv_usage_settled; runs made with replay.py before
     it recorded this leave it blank; the server log can't tell, it stops logging stats when idle).
  4. Mid-run compiles: compile messages logged after engine init (one can swamp a 2-point difference),
     and the resolved async-scheduling mode (logged by fork 387fe096+; blank before).
Prints one markdown table; runs without a timeline or log get blanks.
"""
import glob
import json
import os
import re
import statistics
import sys

ROOT = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
COMPILE_RE = re.compile(r"Compilation of|Compiling |compiling ", re.I)
ASYNC_RE = re.compile(r"Scheduler: policy=\S+ async_scheduling=(\w+)")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def timeline(path):
    try:
        tl = json.load(open(path))
    except (OSError, ValueError):
        return None
    r = dict(pins=0, nopins=0, src={}, ttls=[], returned=0, expired=0, open_at_end=0, holds=[])
    for job, evs in tl.items():
        if job == "warmup":
            continue
        pin_t = None
        for e in evs:
            if "pinned_time" in e or "not_pinned_time" in e:
                kind = "pin" if "pinned_time" in e else "nopin"
                r["pins" if kind == "pin" else "nopins"] += 1
                key = f"{kind}:{e.get('ttl_source', '?')}"
                r["src"][key] = r["src"].get(key, 0) + 1
                if kind == "pin":
                    if isinstance(e.get("ttl"), (int, float)):  # exp. 1 code didn't log the TTL
                        r["ttls"].append(float(e["ttl"]))
                    pin_t = e["pinned_time"]
            elif "Request_arrival_time" in e and pin_t is not None:
                r["returned"] += 1  # next turn arrived while the cache was still pinned
                r["holds"].append(e["Request_arrival_time"] - pin_t)
                pin_t = None
            elif "unpinned_time" in e and pin_t is not None:
                r["expired"] += 1  # TTL ran out (or memory forced it) before the agent came back
                r["holds"].append(e["unpinned_time"] - pin_t)
                pin_t = None
        if pin_t is not None:
            r["open_at_end"] += 1
    return r


def server_log(path):
    if not os.path.exists(path):
        return None
    compiles, after_init, async_sched = 0, False, None
    for line in open(path, errors="replace"):
        m = ASYNC_RE.search(line)
        if m:
            async_sched = m.group(1)
        if "init engine" in line:
            after_init = True
            continue
        if after_init and COMPILE_RE.search(line):
            compiles += 1
    return dict(compiles=compiles, async_sched=async_sched)


def fmt(x, f="{:.2f}"):
    return "" if x is None else f.format(x)


def main(root=ROOT):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "runs", "*", "*"))):
        summ = os.path.join(d, "replay", "summary.json")
        if not os.path.exists(summ):
            continue
        s = json.load(open(summ))
        tl = timeline(os.path.join(d, "scheduler_timestamps"))
        lg = server_log(os.path.join(d, "server.log"))
        pre = (s.get("server_counters_delta") or {}).get("num_preemptions")
        row = [os.path.relpath(d, os.path.join(root, "runs")).replace(os.sep, "/"),
               fmt(s.get("jct_mean"), "{:.1f}"), fmt(s.get("cache_hit_rate"), "{:.1%}"), fmt(pre, "{:.0f}")]
        if tl and (tl["pins"] or tl["nopins"]):
            src = ", ".join(f"{k} {v}" for k, v in sorted(tl["src"].items()))
            row += [str(tl["pins"]), str(tl["nopins"]), src,
                    fmt(statistics.median(tl["ttls"]) if tl["ttls"] else None),
                    fmt(pct(tl["ttls"], 0.9)), fmt(max(tl["ttls"]) if tl["ttls"] else None),
                    f"{tl['returned']}/{tl['expired']}", fmt(statistics.mean(tl["holds"]) if tl["holds"] else None),
                    str(tl["open_at_end"])]
        else:
            row += [""] * 9
        row += [fmt(s.get("kv_usage_settled"), "{:.1%}"), "" if not lg else str(lg["compiles"]),
                (lg or {}).get("async_sched") or ""]
        rows.append(row)

    head = ["run", "JCT mean (s)", "hit rate", "preempt.", "pins", "no-pins", "decisions by ttl_source",
            "TTL p50", "TTL p90", "TTL max", "returned/expired", "mean hold (s)", "open pins at end",
            "KV usage after settle", "compiles after init",
            "async sched."]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
