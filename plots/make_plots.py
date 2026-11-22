"""Figures and a summary table for the paper, from results/ (see plots/fetch_results.sh).

Sweeps compared (both at the same KV cache: 1,591 blocks x 32 = 50,912 tokens, same trace):
  TPU v5e : results/runs/pilot (2/4/6 agents, 16 sessions), results/runs/pilot_load (8/12/16, 48)
  GPU L4  : results/runs/l4_pilot, results/runs/l4_pilot_load
Policies: LRU = vLLM prefix caching (fcfs); Continuum = static 2 s TTL (public implementation).
Prefill profiles (bench/profile.sh): results/runs/profile_<accelerator>/prefill_profile.json.

  python3 plots/make_plots.py            # writes plots/*.png, plots/*.pdf, plots/summary.md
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

PLATFORMS = [  # (label, sweeps, profile dir)
    ("TPU v5e", ["pilot", "pilot_load"], "profile_v5litepod-1"),
    ("GPU L4", ["l4_pilot", "l4_pilot_load"], "profile_nvidia-l4"),
]
POLICIES = [("baseline", "LRU (vLLM)"), ("continuum", "Continuum (2 s TTL)")]

# Validated categorical slots (dataviz reference palette, light mode) + neutral ink. Policies keep
# blue/orange in every figure; platforms get their own pair (aqua/violet, validated together) so a
# color never means a policy in one figure and a platform in another. Aqua is < 3:1 on white, so
# platform lines are always direct-labeled.
SERIES = ["#2a78d6", "#eb6834"]
PLATFORM_COLORS = ["#1baf7a", "#6250d6"]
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


def load_runs():
    """{platform: {policy: {agents: summary}}}"""
    data = {}
    for label, sweeps, _ in PLATFORMS:
        for sweep in sweeps:
            for f in glob.glob(os.path.join(RESULTS, sweep, "*", "replay", "summary.json")):
                run = os.path.basename(os.path.dirname(os.path.dirname(f)))
                policy, conc = run.rsplit("_c", 1)
                data.setdefault(label, {}).setdefault(policy, {})[int(conc)] = json.load(open(f))
    return data


def series(data, platform, policy, key):
    runs = data.get(platform, {}).get(policy, {})
    xs = sorted(runs)
    return xs, [key(runs[x]) for x in xs]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote plots/{name}.png/.pdf")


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
    save(fig, name)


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
    save(fig, "fig_continuum_gain")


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
    for col, (label, p) in enumerate(profiles):
        over = p["overhead"]["median"]
        xs = [pt["tokens"] for pt in p["cold"]]
        ys = [1e3 * max(pt["median"] - over, 0) for pt in p["cold"]]
        fit = p.get("cold_fit_net_of_overhead")
        ax, rax = axes[0][col], axes[1][col]
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.5, color=SERIES[0], label="measured")
        if fit:
            fx = [fit["a"] + fit["b"] * x + fit["c"] * x * x for x in xs]
            ax.plot(xs, [1e3 * v for v in fx], linestyle="--", color=SERIES[1],
                    label="quadratic fit (paper's model)")
            rax.axhline(0, color=INK2, linewidth=1)
            rax.plot(xs, [1e3 * r for r in fit["residuals"]], marker="o", markersize=3,
                     linewidth=1.2, color=SERIES[0])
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
    save(fig, "fig_prefill_cost")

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
    save(fig, "fig_prefill_warm")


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
                pre = int(s["server_counters_delta"]["num_preemptions"] or 0)
                lines.append(f"| {platform} | {c} | {plabel} | {s['jct_mean']:.1f} | {s['jct_p90']:.1f} | "
                             f"{s['ttft_p90']:.2f} | {100 * s['cache_hit_rate']:.1f}% | "
                             f"{s['prefill_amplification']:.2f}× | {pre} | {d} |")
    path = os.path.join(OUT, "summary.md")
    with open(path, "w") as f:
        f.write("# Results: LRU vs. Continuum (2 s TTL), TPU v5e vs. GPU L4\n\n"
                "Same model (Qwen3-4B), trace (SWE-bench, sha256 facf97c7…), vLLM fork and KV cache "
                "(50,912 tokens); one seed each. Generated by plots/make_plots.py.\n\n")
        f.write("\n".join(lines) + "\n")
    print("wrote plots/summary.md")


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
    fig_prefill_profiles()
    table(data)


if __name__ == "__main__":
    main()
