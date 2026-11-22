"""Figures and a summary table for the paper, from results/ (see plots/fetch_results.sh).

All at the same KV cache (1,591 blocks x 32 = 50,912 tokens) and trace; see bench/EXPERIMENTS.md.
  plots/exp1_static_ttl/  experiment 1: LRU vs. Continuum static 2 s TTL
        TPU v5e: results/runs/pilot (2/4/6 agents, 16 sessions), pilot_load (8/12/16, 48)
        GPU L4 : results/runs/l4_pilot, l4_pilot_load
  plots/profiles/         prefill (recompute) cost per chip: results/runs/profile_<accelerator>/
  plots/exp2_cost_ttl/    experiment 2: LRU vs. static 2 s TTL vs. the paper's cost-based TTL
        regime A (recorded gaps): <dev>_cost_trace (+ LRU from pilot_load / l4_pilot_load)
        regime B (TraceLab gaps): <dev>_cost_tracelab
Each folder has png + pdf figures and a summary.md table.

  python3 plots/make_plots.py
Missing inputs (e.g. a profile not run yet) are skipped with a note.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "runs")
OUT = os.path.join(ROOT, "plots")
EXP1, PROF, EXP2 = "exp1_static_ttl", "profiles", "exp2_cost_ttl"

PLATFORMS = [  # (label, experiment-1 sweeps, profile dir)
    ("TPU v5e", ["pilot", "pilot_load"], "profile_v5litepod-1"),
    ("GPU L4", ["l4_pilot", "l4_pilot_load"], "profile_nvidia-l4"),
]
# Experiment 2: {regime: {platform: sweeps}}; regime A's LRU runs are experiment 1's (same sessions,
# same recorded gaps; the tool history only affects Continuum).
REGIMES = [
    ("A: recorded tool gaps", {"TPU v5e": ["pilot_load", "v5e_cost_trace"],
                               "GPU L4": ["l4_pilot_load", "l4_cost_trace"]}),
    ("B: TraceLab tool gaps (cap 60 s)", {"TPU v5e": ["v5e_cost_tracelab"],
                                         "GPU L4": ["l4_cost_tracelab"]}),
]
POLICIES = [("baseline", "LRU (vLLM)"), ("continuum", "Continuum (2 s TTL)")]
POLICIES3 = POLICIES + [("continuum-cost", "Continuum (cost-based TTL)")]

# Validated categorical slots (dataviz reference palette, light mode) + neutral ink. Policies keep
# blue / orange / aqua (slots 1-3, in order) in every figure; platforms get their own pair
# (yellow / violet, validated together) so a color never means a policy in one figure and a platform
# in another. Aqua and yellow are < 3:1 on white: those lines are direct-labeled, and every folder
# has a summary.md table.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
PLATFORM_COLORS = ["#eda100", "#6250d6"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False,
})


def load_sweeps(sweeps):
    """{policy: {agents: summary}} over the given sweeps (later sweeps win on a clash)."""
    runs = {}
    for sweep in sweeps:
        for f in glob.glob(os.path.join(RESULTS, sweep, "*", "replay", "summary.json")):
            run = os.path.basename(os.path.dirname(os.path.dirname(f)))
            policy, conc = run.rsplit("_c", 1)
            runs.setdefault(policy, {})[int(conc)] = json.load(open(f))
    return runs


def load_runs():
    """Experiment 1: {platform: {policy: {agents: summary}}}"""
    return {label: load_sweeps(sweeps) for label, sweeps, _ in PLATFORMS}


def series(data, platform, policy, key):
    runs = data.get(platform, {}).get(policy, {})
    xs = sorted(runs)
    return xs, [key(runs[x]) for x in xs]


def save(fig, name):
    """name is relative to plots/, e.g. "exp1_static_ttl/fig_jct"."""
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote plots/{name}.png/.pdf")


def write_md(name, text):
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote plots/{name}")


def preemptions(s):
    return int(s["server_counters_delta"]["num_preemptions"] or 0)


def fig_policy_facets(data, name, ylabel, key, title, ylim0=True):
    """One panel per platform, LRU vs Continuum vs number of agents."""
    fig, axes = plt.subplots(1, len(PLATFORMS), figsize=(9, 3.4), sharey=False)
    for ax, (platform, _, _) in zip(axes, PLATFORMS):
        for (policy, plabel), color in zip(POLICIES, SERIES):
            xs, ys = series(data, platform, policy, key)
            if xs:
                ax.plot(xs, ys, marker="o", color=color, label=plabel)
        ax.set_title(platform)
        ax.set_xlabel("concurrent agents")
        ax.set_xticks([2, 4, 6, 8, 12, 16])
        if ylim0:
            ax.set_ylim(bottom=0)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"{EXP1}/{name}")


def fig_gain(data):
    """Continuum's completion-time change vs LRU, both platforms on one axis (same unit: %)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (stat, title) in zip(axes, [("jct_mean", "mean"), ("jct_p90", "p90")]):
        for (platform, _, _), color in zip(PLATFORMS, PLATFORM_COLORS):
            base = data.get(platform, {}).get("baseline", {})
            cont = data.get(platform, {}).get("continuum", {})
            xs = sorted(set(base) & set(cont))
            ys = [100 * (cont[x][stat] / base[x][stat] - 1) for x in xs]
            if xs:
                ax.plot(xs, ys, marker="o", color=color, label=platform)
                ax.annotate(f"{platform} {ys[-1]:+.0f}%", (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", color=INK2, fontsize=9)
        ax.set_xlim(right=20)  # room for the direct labels
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_title(f"{title} job completion time")
        ax.set_xlabel("concurrent agents")
        ax.set_xticks([2, 4, 6, 8, 12, 16])
    axes[0].set_ylabel("change vs. LRU (%)  (lower is better)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Continuum (2 s TTL) vs. LRU at the same KV cache size (50,912 tokens)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"{EXP1}/fig_continuum_gain")


def fig_prefill_profiles():
    """Cold prefill time vs prompt length per chip, with the paper's quadratic fit."""
    profiles = []
    for label, _, pdir in PLATFORMS:
        f = os.path.join(RESULTS, pdir, "prefill_profile.json")
        if os.path.exists(f):
            profiles.append((label, json.load(open(f))))
        else:
            print(f"note: no prefill profile for {label} ({f}); skipping it")
    if not profiles:
        return
    fig, axes = plt.subplots(2, len(profiles), figsize=(4.6 * len(profiles), 6),
                             sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}, squeeze=False)
    pcolor = dict(zip([pl for pl, _, _ in PLATFORMS], PLATFORM_COLORS))
    for col, (label, p) in enumerate(profiles):
        over = p["overhead"]["median"]
        xs = [pt["tokens"] for pt in p["cold"]]
        ys = [1e3 * max(pt["median"] - over, 0) for pt in p["cold"]]
        fit = p.get("cold_fit_net_of_overhead")
        ax, rax = axes[0][col], axes[1][col]
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.5, color=pcolor[label], label="measured")
        if fit:
            fx = [fit["a"] + fit["b"] * x + fit["c"] * x * x for x in xs]
            ax.plot(xs, [1e3 * v for v in fx], linestyle="--", color=INK,
                    label="quadratic fit (paper's model)")
            rax.axhline(0, color=INK2, linewidth=1)
            rax.plot(xs, [1e3 * r for r in fit["residuals"]], marker="o", markersize=3,
                     linewidth=1.2, color=pcolor[label])
            rax.set_ylabel("residual (ms)")
            ax.text(0.02, 0.95, f"max fit error {100 * fit['max_rel_residual']:.0f}%",
                    transform=ax.transAxes, va="top", color=INK2, fontsize=9)
        ax.set_title(label)
        ax.set_ylim(bottom=0)
        rax.set_xlabel("prompt tokens recomputed (cold cache)")
    axes[0][0].set_ylabel("prefill time (ms, net of overhead)")
    axes[0][0].legend(loc="lower right")
    fig.suptitle("Recompute cost of an evicted KV cache (Continuum's Prefill-Reload)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"{PROF}/fig_prefill_cost")

    # Warm: N new tokens after a cached P-token prefix; prefixes as a one-hue magnitude ramp.
    ramp = ["#9ec2ee", "#5b9be4", "#2a78d6", "#174f97"]  # light -> dark blue
    fig, axes = plt.subplots(1, len(profiles), figsize=(4.6 * len(profiles), 3.4), squeeze=False)
    for col, (label, p) in enumerate(profiles):
        ax = axes[0][col]
        prefixes = sorted({pt["prefix"] for pt in p.get("warm", [])})
        for prefix, color in zip(prefixes, ramp[-len(prefixes):] if prefixes else ramp):
            pts = sorted((pt for pt in p["warm"] if pt["prefix"] == prefix), key=lambda q: q["new"])
            ax.plot([q["new"] for q in pts], [1e3 * q["median"] for q in pts], marker="o",
                    markersize=4, linewidth=1.5, color=color, label=f"{prefix:,} cached")
        ax.set_xscale("log", base=2)
        news = sorted({pt["new"] for pt in p.get("warm", [])})
        if news:
            ax.set_xticks(news)
            ax.set_xticklabels([f"{n:,}" for n in news], rotation=45)
            ax.minorticks_off()
        ax.set_title(label)
        ax.set_xlabel("new prompt tokens after the cached prefix")
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("request latency (ms)")
    axes[0][0].legend(loc="upper left", title="prefix", fontsize=8, title_fontsize=8)
    fig.suptitle("Prefill of new tokens on top of a cached prefix (an agent resuming)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"{PROF}/fig_prefill_warm")


def table(data):
    lines = ["| Platform | Agents | Policy | JCT mean (s) | JCT p90 (s) | TTFT p90 (s) | Cache hit | "
             "Prefill amp. | Preemptions | Δ JCT vs LRU |", "|---|---|---|---|---|---|---|---|---|---|"]
    for platform, _, _ in PLATFORMS:
        runs = data.get(platform, {})
        for c in sorted(set(runs.get("baseline", {})) | set(runs.get("continuum", {}))):
            for policy, plabel in POLICIES:
                s = runs.get(policy, {}).get(c)
                if not s:
                    lines.append(f"| {platform} | {c} | {plabel} | *missing* | | | | | | |")
                    continue
                b = runs.get("baseline", {}).get(c)
                d = "" if policy == "baseline" or not b else f"{100 * (s['jct_mean'] / b['jct_mean'] - 1):+.1f}%"
                pre = preemptions(s)
                lines.append(f"| {platform} | {c} | {plabel} | {s['jct_mean']:.1f} | {s['jct_p90']:.1f} | "
                             f"{s['ttft_p90']:.2f} | {100 * s['cache_hit_rate']:.1f}% | "
                             f"{s['prefill_amplification']:.2f}× | {pre} | {d} |")
    write_md(f"{EXP1}/summary.md",
             "# Experiment 1: LRU vs. Continuum (2 s TTL), TPU v5e vs. GPU L4\n\n"
             "Same model (Qwen3-4B), trace (SWE-bench, sha256 facf97c7…), vLLM fork and KV cache "
             "(50,912 tokens); one seed each. Generated by plots/make_plots.py.\n\n"
             + "\n".join(lines) + "\n")


# ---------------------------------------------------------------- experiment 2: cost-based TTL
def load_exp2():
    """{regime: {platform: {policy: {agents: summary}}}}"""
    return {regime: {pl: load_sweeps(sw) for pl, sw in by_pl.items()} for regime, by_pl in REGIMES}


def exp2_agents(runs):
    """Agent counts where the cost-based policy ran (the experiment's grid)."""
    return sorted(runs.get("continuum-cost", {}))


def fig_exp2_facets(exp2, name, ylabel, key, title, ylim0=True):
    """Rows = gap regime, columns = platform; LRU / static / cost vs. agents."""
    fig, axes = plt.subplots(len(REGIMES), len(PLATFORMS), figsize=(9, 6.2), squeeze=False)
    for r, (regime, _) in enumerate(REGIMES):
        for c, (platform, _, _) in enumerate(PLATFORMS):
            ax, runs = axes[r][c], exp2[regime][platform]
            xs_grid = exp2_agents(runs)
            for (policy, plabel), color in zip(POLICIES3, SERIES):
                xs = [x for x in xs_grid if x in runs.get(policy, {})]
                if xs:
                    ys = [key(runs[policy][x]) for x in xs]
                    ax.plot(xs, ys, marker="o", color=color, label=plabel)
            if not xs_grid:
                ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color=INK2)
            ax.set_title(f"{platform}, {regime}", fontsize=10)
            ax.set_xticks([8, 12, 16])
            if ylim0:
                ax.set_ylim(bottom=0)
            if r == len(REGIMES) - 1:
                ax.set_xlabel("concurrent agents")
        axes[r][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for row in axes:
        for ax in row:
            if len(ax.get_legend_handles_labels()[1]) > len(labels):
                handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=11)
    fig.legend(handles, labels, loc="upper left", ncol=3, fontsize=9, bbox_to_anchor=(0.005, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, f"{EXP2}/{name}")


def fig_exp2_cost_vs_static(exp2):
    """The central readout: what the cost rule adds over the fixed 2 s TTL, per platform.
    (cost - static) mean JCT as % of that platform's LRU; negative = the cost rule is faster."""
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(9, 3.4), sharey=True)
    for ax, (regime, _) in zip(axes, REGIMES):
        for (platform, _, _), color in zip(PLATFORMS, PLATFORM_COLORS):
            runs = exp2[regime][platform]
            base, st, co = (runs.get(k, {}) for k in ("baseline", "continuum", "continuum-cost"))
            xs = sorted(set(base) & set(st) & set(co))
            ys = [100 * (co[x]["jct_mean"] - st[x]["jct_mean"]) / base[x]["jct_mean"] for x in xs]
            if xs:
                ax.plot(xs, ys, marker="o", color=color, label=platform)
                ax.annotate(f"{platform} {ys[-1]:+.1f} pp", (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", color=INK2, fontsize=9)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xlim(6, 20)
        ax.set_xticks([8, 12, 16])
        ax.set_title(regime, fontsize=10)
        ax.set_xlabel("concurrent agents")
    axes[0].set_ylabel("cost-based − 2 s TTL\n(mean JCT, % of LRU; < 0 = cost better)")
    fig.suptitle("What the paper's cost model adds over the fixed 2 s TTL, per chip",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"{EXP2}/fig_cost_vs_static")


def ttl_choices(sweep, run):
    """TTLs the cost rule chose in one run, from the Continuum timeline (scheduler_timestamps,
    {job_id: [event, ...]}): pinned_time and not_pinned_time events carry the decision's "ttl"
    (0 when not pinned). None if absent."""
    f = os.path.join(RESULTS, sweep, run, "scheduler_timestamps")
    if not os.path.exists(f):
        return None
    try:
        tl = json.load(open(f))
    except ValueError:
        return None
    ttls = []

    def walk(o):
        if isinstance(o, dict):
            if ("pinned_time" in o or "not_pinned_time" in o) and isinstance(o.get("ttl"), (int, float)):
                ttls.append(float(o["ttl"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(tl)
    return ttls or None


def fig_exp2_ttls(exp2):
    """Distribution of the TTLs chosen by the cost rule, per platform (regime B, all agent counts)."""
    regime, by_pl = REGIMES[1]
    found = []
    for (platform, _, _), color in zip(PLATFORMS, PLATFORM_COLORS):
        ttls = []
        for sweep in by_pl[platform]:
            for d in glob.glob(os.path.join(RESULTS, sweep, "continuum-cost_c*")):
                ttls += ttl_choices(sweep, os.path.basename(d)) or []
        if ttls:
            found.append((platform, color, sorted(ttls)))
    if not found:
        print("note: no cost-rule TTL timelines yet; skipping fig_ttl_choices")
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for platform, color, ttls in found:
        n = len(ttls)
        ax.step(ttls, [(i + 1) / n for i in range(n)], where="post", color=color, label=platform)
        ax.annotate(f"{platform}: {100 * sum(t == 0 for t in ttls) / n:.0f}% not pinned, "
                    f"median {ttls[n // 2]:.1f} s", (0.98, 0.1 + 0.1 * len(ax.texts)),
                    xycoords="axes fraction", ha="right", color=INK2, fontsize=9,
                    bbox=dict(fc=SURFACE, ec="none", pad=1))
    ax.axvline(2.0, color=INK2, linewidth=1, linestyle=":")
    ax.text(2.0, 0.95, "static 2 s TTL ", color=INK2, fontsize=8, ha="right",
            transform=ax.get_xaxis_transform())
    ax.set_xlabel("TTL chosen at a tool call (s; 0 = not pinned)")
    ax.set_ylabel("fraction of tool calls")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")
    ax.set_title(f"TTLs chosen by the cost rule ({regime})", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, f"{EXP2}/fig_ttl_choices")


def table_exp2(exp2):
    lines = ["| Regime | Platform | Agents | Policy | JCT mean (s) | JCT p90 (s) | TTFT p90 (s) | "
             "Cache hit | Prefill amp. | Preemptions | Δ JCT vs LRU |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for regime, _ in REGIMES:
        for platform, _, _ in PLATFORMS:
            runs = exp2[regime][platform]
            for c in exp2_agents(runs):
                b = runs.get("baseline", {}).get(c)
                for policy, plabel in POLICIES3:
                    s = runs.get(policy, {}).get(c)
                    if not s:
                        lines.append(f"| {regime[:1]} | {platform} | {c} | {plabel} | *missing* |"
                                     " | | | | | |")
                        continue
                    d = "" if policy == "baseline" or not b else \
                        f"{100 * (s['jct_mean'] / b['jct_mean'] - 1):+.1f}%"
                    lines.append(f"| {regime[:1]} | {platform} | {c} | {plabel} | {s['jct_mean']:.1f} | "
                                 f"{s['jct_p90']:.1f} | {s['ttft_p90']:.2f} | "
                                 f"{100 * s['cache_hit_rate']:.1f}% | {s['prefill_amplification']:.2f}× | "
                                 f"{preemptions(s)} | {d} |")
    write_md(f"{EXP2}/summary.md",
             "# Experiment 2: LRU vs. static 2 s TTL vs. the paper's cost-based TTL\n\n"
             "Same model, trace, fork and KV cache (50,912 tokens) as experiment 1; 48 sessions, one "
             "seed. Both Continuum policies use a warm tool-latency history. Regime A: recorded tool "
             "gaps (LRU from experiment 1's pilot_load sweeps). Regime B: TraceLab gaps, gap seed 0, "
             "capped at 60 s. See bench/EXPERIMENTS.md. Generated by plots/make_plots.py.\n\n"
             + "\n".join(lines) + "\n")


def main():
    if not os.path.isdir(RESULTS):
        sys.exit("no results/runs; run plots/fetch_results.sh first")
    data = load_runs()
    fig_policy_facets(data, "fig_jct", "mean job completion time (s)", lambda s: s["jct_mean"],
                      "Agent job completion time, LRU vs. Continuum (2 s TTL)")
    fig_policy_facets(data, "fig_prefill_amplification", "prefill amplification (×)",
                      lambda s: s["prefill_amplification"],
                      "Prefill recomputed vs. a never-evicting cache (1× = no waste)")
    fig_policy_facets(data, "fig_cache_hit", "prefix-cache hit rate (%)",
                      lambda s: 100 * s["cache_hit_rate"],
                      "Prefix-cache hit rate (never-evicting ideal: 93.6%)", ylim0=False)
    fig_policy_facets(data, "fig_preemptions", "preemptions per run",
                      lambda s: s["server_counters_delta"]["num_preemptions"] or 0,
                      "Running requests preempted for lack of KV blocks")
    fig_gain(data)
    table(data)
    fig_prefill_profiles()
    exp2 = load_exp2()
    if any(exp2_agents(runs) for by_pl in exp2.values() for runs in by_pl.values()):
        fig_exp2_facets(exp2, "fig_jct", "mean job completion time (s)", lambda s: s["jct_mean"],
                        "Job completion time: LRU vs. 2 s TTL vs. cost-based TTL")
        fig_exp2_facets(exp2, "fig_prefill_amplification", "prefill amplification (×)",
                        lambda s: s["prefill_amplification"],
                        "Prefill recomputed vs. a never-evicting cache (1× = no waste)")
        fig_exp2_facets(exp2, "fig_preemptions", "preemptions per run", preemptions,
                        "Running requests preempted for lack of KV blocks")
        fig_exp2_cost_vs_static(exp2)
        fig_exp2_ttls(exp2)
        table_exp2(exp2)
    else:
        print("note: no experiment-2 results yet; skipping plots/exp2_cost_ttl")


if __name__ == "__main__":
    main()
