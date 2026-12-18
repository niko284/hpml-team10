"""Build the quantitative figures and result tables from the archived CSVs."""

import collections as co
import csv
import math
import statistics as st
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from reproduce import export, verify
from build_dashboard import render

if not __debug__:
    raise RuntimeError("Run without -O to enable the checks")
export(verify())
ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "results" / "studies"
O = ROOT / "results" / "dashboard"
F = O / "figures"
F.mkdir(parents=True, exist_ok=True)
(O / "tables").mkdir(exist_ok=True)


def read(name):
    path = {
        "matched72": ROOT / "results/matched/measurements.csv",
        "matched24": ROOT / "results/matched/a100/measurements.csv",
    }.get(name, E / (name + ".csv"))
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (O / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def group(rows, *keys):
    d = co.defaultdict(list)
    for x in rows:
        d[tuple(x[k] for k in keys)].append(x)
    return d


def sel(rows, **kw):
    return [x for x in rows if all(x[k] == str(v) for k, v in kw.items())]


def avg(rows, k):
    return st.mean(float(x[k]) for x in rows)


def gain(x, y):
    return 100 * (1 - float(x) / float(y))


I = read("repository_inventory")
Y = read("scaling")
C = read("profiles")
B = read("capacity")
A = read("admission")
V = read("paired_validation")
M = read("matched72") + read("matched24")
hw = read("hardware")
run = read("running")
W = read("workloads")
devs = ["l4", "a100", "v5e", "v6e"]
dnames = ["L4", "A100", "v5e", "v6e"]
traces = ["swebench", "gaia", "codex"]
labels = ["SWE-bench", "GAIA", "Codex"]
pols = [
    "baseline",
    "always_hold",
    "continuum",
    "cost",
    "bnow",
    "ema",
    "dist",
    "cost_release",
]
for z in M:
    m = {"device": z["device"], "policy": z["policy"], "repeat": z["repeat"]}
    (r,) = sel(run, **m)
    (v,) = sel(hw, source=z["summary"])
    assert (
        v["requests_ok"] == "536"
        and v["requests_failed"] == "0"
        and v["kv_tokens"] == "50912"
    )
    assert float(z["jct_mean"]) == float(v["jct_mean"]) and float(
        z["num_preemptions"]
    ) == float(r["preemptions"])
for d in devs:
    for p in pols:
        assert len(sel(M, device=d, policy=p)) == 3
assert len(M) == 96
for x in Y:
    (t,) = sel(W, source=x["source"], sessions=x["n"], seed=x["seed"])
    assert x["workload"] == t["sha256"] and x["requests_ok"] == t["requests"]
for data, keys, n, field, digest, ref in [
    (
        Y,
        ["series", "source", "device", "agents", "kv_tokens"],
        8,
        "jct_mean",
        "workload",
        "cost",
    ),
    (C, ["device", "trace"], 9, "mean_jct_s", "input_sha256", "paper_ttl"),
    (B, ["workload", "kv"], 3, "mean_jct", "input_sha256", "paper_ttl"),
]:
    for k, z in group(data, *keys, "seed").items():
        assert (
            n == len(z) == len({x["policy"] for x in z})
            and len({x[digest] for x in z}) == 1
        )

        def refval(pol, items=z, key=field):
            return sel(items, policy=pol)[0][key]

        for x in z:
            x["vs_ttl"] = gain(x[field], refval(ref))
            if n > 3:
                x["vs_lru"] = gain(x[field], refval("baseline"))
            if n == 8:
                x["vs_table"] = gain(x[field], refval("paper_ttl"))
                assert math.isclose(
                    x["vs_ttl"], float(x["gain_pct_vs_cost"]), abs_tol=1e-8
                )
    results = []
    for k, z in group(data, *keys, "policy").items():
        assert len(z) == 3 and {x["seed"] for x in z} == {"0", "2", "3"}
        item = dict(zip(keys + ["policy"], k))
        item.update(
            JCT_s=avg(z, field),
            sd_s=st.stdev(float(x[field]) for x in z),
            gain_vs_TTL_pct=avg(z, "vs_ttl"),
            gain_sd_pp=st.stdev(x["vs_ttl"] for x in z),
            gain_min_pct=min(x["vs_ttl"] for x in z),
            gain_max_pct=max(x["vs_ttl"] for x in z),
        )
        for v in (
            "vs_lru",
            "vs_table",
            "return_B",
            "decode_B",
            "pressure_mean",
            "preemptions",
        ):
            if v in z[0]:
                item[v] = avg(z, v)
        results.append(item)
    save({8: "scaling_means", 9: "profile_means", 3: "capacity_means"}[n], results)
for r in sel(B, kv=207840):
    (c,) = sel(C, device="af", trace=r["workload"], policy=r["policy"], seed=r["seed"])
    (b,) = sel(B, kv=152736, workload=r["workload"], policy=r["policy"], seed=r["seed"])
    assert float(r["mean_jct"]) == float(c["mean_jct_s"])
    assert b["input_sha256"] == c["input_sha256"] == r["input_sha256"]


def get(name):
    return sel(I, repo="continuum_gpu", suite=name)


archive = []
for suite in ["sim_a100full", "sim_release_cost"]:
    for x in get(suite):
        x["test"] = x["source"].split("/")[2]
    for key, z in group(
        get(suite), "test", "workload", "agents", "sessions", "kv_tokens", "seed"
    ).items():
        if key[0] == "nsess":
            continue
        t = {x["policy"]: x for x in z}
        assert len(t) == len(z) and all(x["failed"] == "0" for x in z)
        for r in z:
            item = {
                k: r[k]
                for k in [
                    "suite",
                    "test",
                    "workload",
                    "agents",
                    "sessions",
                    "kv_tokens",
                    "seed",
                    "policy",
                    "mean",
                    "p90",
                    "preemptions",
                ]
            }
            for p, field in [
                ("baseline", "vs_lru"),
                ("paper_ttl", "vs_ttl"),
                ("cost_k2", "vs_lazy"),
            ]:
                item[field] = gain(r["mean"], t[p]["mean"]) if p in t else ""
            archive.append(item)
save("original_policy_pairs", archive)


def arc(w, a, p, rec=False):
    return sel(
        archive,
        workload=w,
        agents=a,
        policy=p,
        test=("codex_rec" if rec else "codex_tl")
        if w == "codex"
        else "wildclaw"
        if w == "wildclaw"
        else "swebench_gaia",
    )


def scaled(n, k, p):
    return sel(Y, series="extended", agents=n, kv_tokens=k, policy=p)


def fixed(d, p):
    return avg(sel(M, device=d, policy=p), "jct_mean")


def cohort(w, k, p):
    return sel(B, workload=w, kv=k, policy=p)


checked = []
for groupkeys, z in group(I, "repo", "group", "suite", "kind").items():
    checked.append(
        dict(
            zip(["repo", "group", "suite", "kind"], groupkeys),
            records=len(z),
            reported_failures=sum(float(x["failed"] or 0) > 0 for x in z),
            distinct_hashes=len({x["record_sha256"] for x in z}),
        )
    )
save("coverage", checked)
save("failed_records", [r for r in I if float(r["failed"] or 0) > 0])
print(
    "Checked",
    len(M),
    "hardware comparisons,",
    len(Y),
    len(C),
    len(B),
    "simulation records,",
    len(I),
    "archive entries.",
)


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8194a1",
        "text.color": "#102d41",
        "axes.labelcolor": "#102d41",
        "xtick.color": "#193747",
        "ytick.color": "#193747",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "grid.color": "#d9e2e7",
        "grid.linewidth": 0.6,
    }
)
navy, teal, rust, gold, gray = "#154c7c", "#007268", "#b64016", "#ad6800", "#73899b"


def finish(f, name):
    f.savefig(
        F / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    f.savefig(F / (name + ".png"), bbox_inches="tight", pad_inches=0.035, dpi=210)
    plt.close(f)


def key(col, m, label):
    return Line2D(
        [], [], linestyle="none", color=col, marker=m, markersize=5, label=label
    )


def setup(ax, yn, yt):
    ax.set_yticks(yn, yt)
    ax.grid(axis="x")
    ax.set_ylim(max(yn) + 0.52, min(yn) - 0.52)
    ax.axvline(0, color="#677b88", lw=0.85)


def leg(f, handles, n):
    f.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=n,
        columnspacing=1.6,
        handletextpad=0.2,
    )


# Hardware separates the overall improvement from the incremental gain.
f, (a, b) = plt.subplots(
    1, 2, figsize=(6.78, 1.54), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.4}
)
yn = np.arange(4)
setup(a, yn, dnames)
setup(b, yn, dnames)
a.set_title("(a) Continuum TTL vs. LRU", pad=6)
b.set_title("(b) Additional gain vs. Continuum TTL", pad=6)
g = [gain(fixed(d, "cost"), fixed(d, "baseline")) for d in devs]
a.barh(yn, g, height=0.42, color=navy)
for i, n in enumerate(g):
    a.text(n + 0.52, i, f"{n:.1f}%", va="center", fontsize=7.7)
a.set(xlim=(0, 27.6), xticks=np.arange(0, 26, 5), xlabel="Mean JCT reduction (%)")
b.set(xlim=(-5.35, 2.1), xticks=np.arange(-5, 3), xlabel="Mean JCT reduction (%)")
handles = []
for i, (p, c, m, t) in enumerate(
    zip(
        pols[-4:],
        [navy, teal, gold, rust],
        ["o", "s", "^", "D"],
        ["Current $B$", "Moving average", "Distribution", "Lazy Release"],
    )
):
    b.scatter(
        [gain(fixed(d, p), fixed(d, "cost")) for d in devs],
        yn + (i - 1.5) * 0.208,
        c=c,
        marker=m,
        s=18,
        edgecolor="white",
        linewidth=0.4,
        zorder=5,
    )
    handles.append(key(c, m, t))
for i in (0.5, 1.5, 2.5):
    b.axhline(i, color="#dae3e8", lw=0.5)
b.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.07, -0.33),
    ncol=4,
    columnspacing=1.4,
    handletextpad=0.14,
)
finish(f, "hardware-gains")
# All nine cells of the factorial experiment.
f, axes = plt.subplots(1, 3, figsize=(6.5, 1.34), gridspec_kw={"wspace": 0.18})


def grid(ax, values, names, rows, title, cmap, norm, fmt):
    ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(rows)), rows)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(0.5, len(names) - 1), minor=True)
    ax.set_yticks(np.arange(0.5, len(rows) - 1), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title(title, pad=5)
    for (i, j), x in np.ndenumerate(values):
        r, g, b, _ = cmap(norm(x))
        ax.text(
            j,
            i,
            fmt(x),
            va="center",
            ha="center",
            fontsize=8.3,
            color="white" if 0.24 * r + 0.67 * g + 0.09 * b < 0.52 else "#122e40",
        )


def diverge(m):
    return colors.LinearSegmentedColormap.from_list(
        "two", [rust, "#f4f6f7", teal]
    ), colors.Normalize(-m, m)


for i, (ax, p, v, title) in enumerate(
    zip(
        axes,
        ["cost", "dist", "cost_release"],
        ["return_B", "vs_ttl", "vs_ttl"],
        [
            "(a) Mean $B$ at return",
            "(b) Distribution gain (%)",
            "(c) Lazy Release gain (%)",
        ],
    )
):
    mat = np.array(
        [
            [avg(scaled(n, k, p), v) for n in (16, 32, 48)]
            for k in (50912, 101824, 152736)
        ]
    )
    cm, norm = (
        diverge(5.5)
        if i
        else (
            colors.LinearSegmentedColormap.from_list("one", ["#f2f6f8", navy]),
            colors.Normalize(1.5, 10),
        )
    )
    grid(
        ax,
        mat,
        ["16", "32", "48"],
        ["50,912", "101,824", "152,736"] if not i else [""] * 3,
        title,
        cm,
        norm,
        lambda x, panel=i: (
            f"{x:.2f}"
            if not panel
            else ("0.0" if abs(x) < 0.05 else f"{x:+.1f}").replace("-", "−")
        ),
    )
    ax.set_xlabel("Concurrent agents")
axes[0].set_ylabel("KV tokens")
finish(f, "scaling-grid")
# Paired seed-level ranges at each A100 budget.
f, axes = plt.subplots(1, 3, figsize=(6.55, 1.34), gridspec_kw={"wspace": 0.18})
for i, (ax, p, v, t) in enumerate(
    zip(
        axes,
        ["paper_ttl", "dist", "cost_release"],
        ["return_B", "vs_ttl", "vs_ttl"],
        [
            "(a) Mean $B$ at return",
            "(b) Distribution gain (%)",
            "(c) Lazy Release gain (%)",
        ],
    )
):
    setup(
        ax,
        [0, 1, 2],
        ["SWE-bench  (27)", "GAIA  (56)", "Codex  (27)"] if i == 0 else [""] * 3,
    )
    ax.set_title(t, pad=6)
    ax.set_xlim(0, 17 if i == 0 else 28.5)
    ax.set_xticks([0, 4, 8, 12, 16] if i == 0 else [0, 5, 10, 15, 20, 25])
    for j, w in enumerate(traces):
        for k, off, c, m in [(152736, -0.15, navy, "s"), (207840, 0.15, rust, "o")]:
            vals = [float(q[v]) for q in cohort(w, k, p)]
            ax.plot([min(vals), max(vals)], [j + off] * 2, color=c, lw=1.25)
            ax.plot(
                st.mean(vals), j + off, marker=m, ms=5, color=c, mec="white", mew=0.45
            )
    for y in (0.5, 1.5):
        ax.axhline(y, color="#dae3e8", lw=0.5)
axes[1].legend(
    handles=[key(navy, "s", "152,736 KV tokens"), key(rust, "o", "207,840 KV tokens")],
    loc="upper center",
    bbox_to_anchor=(0.4, -0.12),
    ncol=2,
    handletextpad=0.2,
)
finish(f, "a100-capacity")

# Admission counterfactual. Read each sensitivity row from the logged experiment.
f, ax = plt.subplots(figsize=(3.31, 1.28))
aa = [A[0], A[1]]
for j, (field, c, mark, t) in enumerate(
    [
        ("Continuum TTL mean JCT s", navy, "o", "Continuum TTL"),
        ("Distribution mean JCT s", teal, "s", "Distribution"),
    ]
):
    v = [float(x[field]) for x in aa]
    ax.plot(v, [0, 1], marker=mark, color=c, ms=5, label=t, lw=1.5)
    for i, s in enumerate(v):
        ax.text(
            s + (-22 if j else 22),
            i,
            f"{s:,.0f}",
            va="center",
            ha="right" if j else "left",
            color=c,
            fontsize=7.5,
        )
ax.set_yticks([0, 1], ["Full input", "First chunk"])
ax.set_ylim(1.4, -0.4)
ax.set_xlim(1460, 2230)
ax.set_xticks([1500, 1700, 1900, 2100])
ax.set_xlabel("Mean JCT (s)")
ax.grid(axis="x")
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.37, 0.97),
    ncol=2,
    handlelength=1.4,
    columnspacing=1,
    handletextpad=0.3,
    fontsize=7.4,
)
finish(f, "admission")
# Earlier repository versus the full-input replay.
f, aa = plt.subplots(1, 2, figsize=(6.68, 1.36), gridspec_kw={"wspace": 0.15})
for i, (ax, pol, old, t) in enumerate(
    zip(
        aa,
        ["dist", "cost_release"],
        ["dist_h10", "cost_k2"],
        ["Distribution", "Lazy Release"],
    )
):
    setup(
        ax,
        [0, 1, 2],
        ["SWE-bench  (27)", "GAIA  (56)", "Codex  (27)"] if not i else [""] * 3,
    )
    for j, (w, n) in enumerate(zip(traces, [27, 56, 27])):
        for k, (z, c, m) in enumerate(
            [(arc(w, n, old), navy, "o"), (cohort(w, 207840, pol), rust, "s")]
        ):
            assert len(z) == 3
            v = avg(z, "vs_ttl")
            ax.barh(j + (k - 0.5) * 0.34, v, color=c, height=0.29)
            ax.text(
                v + 0.55, j + (k - 0.5) * 0.34, f"{v:.1f}", va="center", fontsize=7.3
            )
    ax.set_xlim(0, 44)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_title(t + " gain over Continuum TTL (%)", fontsize=8.2)
aa[0].legend(
    handles=[
        key(navy, "s", "Earlier scheduler"),
        key(rust, "s", "Unified full-input replay"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.97, -0.11),
    ncol=2,
    handletextpad=0.2,
)
finish(f, "archive")
# Generalization of more elaborate release scores.
f, aa = plt.subplots(
    1, 2, figsize=(5.65, 2.18), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.16}
)
cases = [
    ("swebench", 18, 0),
    ("swebench", 27, 0),
    ("gaia", 27, 0),
    ("gaia", 56, 0),
    ("codex", 18, 0),
    ("codex", 27, 0),
    ("codex", 18, 1),
    ("codex", 27, 1),
]
pol = ["costtab_k2", "costq_k2", "costtabq_k2", "costtab_k4"]
l = [
    "SWE-bench 18",
    "SWE-bench 27",
    "GAIA 27",
    "GAIA 56",
    "Codex 18",
    "Codex 27",
    "Recorded Codex 18",
    "Recorded Codex 27",
]
mat = np.array(
    [[avg(arc(w, n, p, rec), "vs_lazy") for p in pol] for w, n, rec in cases]
)
fmt = lambda x: ("0.0" if abs(x) < 0.05 else f"{x:+.1f}").replace("-", "−")
grid(
    aa[0],
    mat,
    ["Table", "Queue", "Both", "Table, 4"],
    l,
    "A100 • Change vs. Lazy Release (%)",
    *diverge(6),
    fmt,
)
mat2 = np.array(
    [
        [
            avg(
                sel(archive, test="gpu_heldout", workload=w, agents=a, policy=p),
                "vs_lazy",
            )
            for p in pol
        ]
        for w, a in [("swebench", 5), ("swebench", 7), ("gaia", 10), ("gaia", 14)]
    ]
)
aa[1].remove()
ax = f.add_axes([0.83, 0.28, 0.41, 0.44])
grid(
    ax,
    mat2,
    ["Table", "Queue", "Both", "Table, 4"],
    ["SWE 5", "SWE 7", "GAIA 10", "GAIA 14"],
    "RTX 5080 • Held out (%)",
    *diverge(6),
    fmt,
)
finish(f, "scoring")
# Validation pairs and release-order outcomes
f, aa = plt.subplots(1, 2, figsize=(6.6, 1.66), gridspec_kw={"wspace": 0.43})
a, b = aa
for d, c, m, t in [("l4", navy, "o", "L4"), ("v5e", rust, "s", "v5e")]:
    z = sel(V, device=d)
    a.scatter(
        [float(x["hardware_mean_s"]) for x in z],
        [100 * (float(x["jct_mean"]) / float(x["hardware_mean_s"]) - 1) for x in z],
        s=19,
        marker=m,
        color=c,
        label=t,
        edgecolor="white",
        linewidth=0.4,
        zorder=5,
    )
a.grid(axis="y")
a.axhline(0, color=gray, lw=1)
a.set(
    xlabel="Measured mean JCT (s)",
    ylabel="Prediction error (%)",
    ylim=(-10, 10),
    yticks=[-10, -5, 0, 5, 10],
)
a.set_title("(a) Held-out hardware timings", pad=5)
a.legend(ncol=2, handletextpad=0.1, loc="upper right", columnspacing=0.6)
for i, (w, c, m) in enumerate(zip(traces, [navy, teal, rust], ["o", "s", "^"])):
    z = sel(C, trace=w, policy="pins_first")
    delta = [
        float(q["preemptions"])
        - float(
            sel(C, device=q["device"], seed=q["seed"], policy="paper_ttl", trace=w)[0][
                "preemptions"
            ]
        )
        for q in z
    ]
    b.scatter(
        delta,
        [v["vs_ttl"] for v in z],
        s=16,
        marker=m,
        color=c,
        label=["SWE", "GAIA", "Codex"][i],
        edgecolor="white",
        linewidth=0.35,
        zorder=5,
    )
b.grid(axis="y")
b.axvline(0, color=gray, lw=0.85)
b.axhline(0, color=gray, lw=0.85)
b.set(xlabel="Change in preemptions per replay", ylabel="Mean JCT gain (%)")
b.set_title("(b) Pins first vs. Continuum TTL", pad=5)
b.legend(
    ncol=3,
    handletextpad=0.05,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.3),
    columnspacing=0.5,
)
finish(f, "validation-pins")


# Produce both policy tables and the full grid from measured values.
def bestrow(vals):
    return " & ".join(
        (r"\textbf{" + f"{v:.1f}" + "}" if v == min(vals) else f"{v:.1f}") for v in vals
    )


def texrows():
    rows = []
    for d, label in zip(devs, dnames):
        vs = [fixed(d, p) for p in pols]
        rows.append(label + " & SWE & 16 & 50,912 & " + bestrow(vs) + r"\\")
    rows.extend(
        [
            r"\midrule",
            r"\multicolumn{12}{@{}l}{\emph{Simulation, 32K context, device-specific capacities and agent limits}}\\",
        ]
    )
    for d, label in zip(
        ["v5", "l4", "ac", "v6", "af"], ["v5e", "L4", "A100", "v6e", "A100"]
    ):
        for w, wl in zip(traces, ["SWE", "GAIA", "Codex"]):
            z = sel(C, device=d, trace=w)
            vs = [
                avg(sel(z, policy=p), "mean_jct_s")
                for p in pols[:3] + ["paper_ttl"] + pols[4:]
            ]
            rows.append(
                label
                + " & "
                + wl
                + " & "
                + z[0]["agents"]
                + " & "
                + format(int(z[0]["kv_tokens"]), ",")
                + " & "
                + bestrow(vs)
                + r"\\"
            )
        if d != "af":
            rows.append(r"\addlinespace[2pt]")
    return "\n".join(rows)


def scaling_tables():
    pages = []
    entries = 0
    for index, (series, devices, sub) in enumerate(
        [
            ("core", ["l4", "a100"], "48 sessions per trace on the L4 and A100"),
            ("core", ["v5e", "v6e"], "48 sessions per trace on v5e and v6e"),
            (
                "extended",
                ["a100", "v6e"],
                "144 SWE-bench, 93 GAIA and 144 Codex sessions on the A100 and v6e",
            ),
        ]
    ):
        out = [
            r"\clearpage",
            r"\section*{Concurrency sweep\quad " + sub + "}",
            r"\begin{table}[!ht]",
            r"\centering",
            r"\caption{Simulated mean JCT (s) over seeds 0, 2 and 3. Bold marks the lowest unrounded mean. $N$ is the agent limit, $K$ is the shared KV capacity in tokens and $\bar B$ is the mean running count at return under Continuum TTL.}",
            r"\footnotesize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{0.86}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrrrrr@{}}",
            r"\toprule",
            r"Device & Trace & $N$ & $K$ & $\bar B$ & LRU & Continuum & Table & Current & Moving & Distribution & Lazy & Pins\\",
            r" & & & & & & TTL & $B=0$ & $B$ & average & & Release & first\\",
            r"\midrule",
        ]
        for d in devices:
            for w, wl in zip(traces, ["SWE", "GAIA", "Codex"]):
                sets = group(
                    sel(Y, device=d, source=w, series=series), "agents", "kv_tokens"
                )
                for n, k in sorted(sets, key=lambda x: tuple(map(int, x))):
                    entries += 1
                    z = sets[n, k]
                    assert len(z) == 24
                    vs = [
                        avg(sel(z, policy=p), "jct_mean")
                        for p in [
                            "baseline",
                            "cost",
                            "paper_ttl",
                            "bnow",
                            "ema",
                            "dist",
                            "cost_release",
                            "pins_first",
                        ]
                    ]
                    val = avg(sel(z, policy="cost"), "return_B")
                    out.append(
                        f"{dnames[devs.index(d)]} & {wl} & {n} & {int(k):,} & {val:.2f} & "
                        + bestrow(vs)
                        + r"\\"
                    )
                out.append(r"\addlinespace[3pt]")
        out += [
            r"\bottomrule\end{tabular*}\end{table}",
            r"\noindent\footnotesize Continuum TTL uses the cold-prefill curve. Table $B=0$ uses the zero-batch column of the cost table. Pins first retains the Continuum timer and releases pins before preemption. Each row holds the session set, gaps and KV budget fixed across the eight policies. The longer replays have their own 16-agent controls.\par\normalsize",
        ]
        pages += out
    assert entries == 165
    return "\n".join(pages)


(O / "tables" / "grid.tex").write_text(scaling_tables(), encoding="utf-8")
(O / "tables" / "means.tex").write_text(texrows() + "\n", encoding="utf-8")

old_pols = [
    "baseline",
    "always_hold",
    "continuum",
    "paper_ttl",
    "bnow",
    "ema_h10",
    "dist_h10",
    "cost_k2",
]
recent = get("sim_table").copy()
for r in get("sim_full_sweep2"):
    if (r["device"], r["workload"], r["agents"]) in [
        ("rtx5080", "swebench", "7"),
        ("rtx5080", "gaia", "14"),
        ("tpu_v5e", "swebench", "5"),
        ("tpu_v5e", "gaia", "10"),
    ] and r["policy"] in old_pols:
        recent.append(r)
for r in get("sim_pressure"):
    if (
        r["device"] == "a100"
        and (r["workload"], r["agents"]) in [("swebench", "8"), ("gaia", "16")]
        and r["policy"] in old_pols
    ):
        recent.append(r)
assert len(recent) == 264
trows = []
for (dev, w, n, g), z in sorted(
    group(recent, "device", "workload", "agents", "gaps").items()
):
    assert (
        len(z) == 24
        and all(x["failed"] == "0" for x in z)
        and len({(x["seed"], x["policy"]) for x in z}) == 24
    )
    assert (
        len({(x["agents"], x["kv_tokens"], x["sessions"], x["gap_cap"]) for x in z})
        == 1
    )
    for y in group(z, "seed").values():
        assert len({x["ok"] for x in y}) == 1
        for x in y:
            x["gain_continuum"] = gain(x["mean"], sel(y, policy="paper_ttl")[0]["mean"])
            x["gain_lru"] = gain(x["mean"], sel(y, policy="baseline")[0]["mean"])
    vv = [avg(sel(z, policy=p), "mean") for p in old_pols]
    devname = {"a100": "A100", "rtx5080": "RTX 5080", "tpu_v5e": "v5e"}[dev]
    trace = {
        "swebench": "SWE",
        "gaia": "GAIA",
        "codex": "Codex",
        "wildclaw": "WildClaw",
    }[w] + (" (rec.)" if g == "trace" else "")
    trows.append(
        f"{devname} & {trace} & {n} & {z[0]['sessions']} & " + bestrow(vv) + r"\\"
    )

(O / "tables" / "recent.tex").write_text("\n".join(trows) + "\n", encoding="utf8")
save(
    "recent_table",
    [
        {
            k: r[k]
            for k in (
                "suite",
                "source",
                "device",
                "workload",
                "agents",
                "sessions",
                "kv_tokens",
                "seed",
                "gaps",
                "policy",
                "ok",
                "failed",
                "mean",
                "p90",
                "preemptions",
                "gain_continuum",
                "gain_lru",
            )
        }
        for r in recent
    ],
)

V16 = read("matched16_sim")
assert len(V16) == 40 and {x["signature"] for x in V16} == {
    r["signature"] for r in read("workload_check")
}
matched = []
for d in devs:

    def sim(p, device=d):
        return float(sel(V16, device=device, policy=p)[0]["mean"])

    for p in pols:
        (x,) = sel(V16, device=d, policy=p)
        assert x["requests"] == "536" and x["failed"] == "0"
        j = fixed(d, p)
        matched.append(
            {
                "device": d,
                "policy": p,
                "hardware": j,
                "predicted": sim(p),
                "hardware_gain": gain(j, fixed(d, "cost")),
                "predicted_gain": gain(sim(p), sim("cost")),
                "error_pct": 100 * (sim(p) / j - 1),
                "hardware_B": avg(sel(run, device=d, policy=p), "running_at_return"),
                "predicted_B": x["return_B"],
            }
        )
save("validation16", matched)

f, aa = plt.subplots(1, 3, figsize=(6.65, 1.44), gridspec_kw={"wspace": 0.23})
for i, (ax, t) in enumerate(
    zip(
        aa,
        [
            "(a) Mean $B$ at return",
            "(b) TTL vs. LRU (%)",
            "(c) Distribution vs. TTL (%)",
        ],
    )
):
    setup(ax, np.arange(4), dnames if not i else [""] * 4)
    ax.set_title(t, pad=5, fontsize=8)
    for j, d in enumerate(devs):
        z = sel(matched, device=d)
        for k, (v, m, c) in enumerate(
            [("hardware", "o", navy), ("predicted", "s", rust)]
        ):
            val = [float(z[3][v + "_B"]), gain(z[3][v], z[0][v]), z[6][v + "_gain"]][i]
            ax.plot(
                val,
                j + (k - 0.5) * 0.28,
                marker=m,
                ms=4.6,
                color=c,
                mec="white",
                mew=0.35,
            )
    for q in (0.5, 1.5, 2.5):
        ax.axhline(q, color="#dae3e8", lw=0.5)
    ax.set_xlim(*[(4, 6.35), (0, 24), (-1.75, 3.1)][i])
    ax.set_xticks([[4, 4.5, 5, 5.5, 6], [0, 5, 10, 15, 20], [-1, 0, 1, 2, 3]][i])
aa[1].legend(
    handles=[key(navy, "o", "Hardware"), key(rust, "s", "Simulation")],
    loc="upper center",
    bbox_to_anchor=(0.45, -0.125),
    ncol=2,
    handletextpad=0.2,
)
finish(f, "matched-validation")

rows = []
for k in (50912, 101824, 152736):
    for n in (16, 32, 48):
        vals = [
            1 - avg(scaled(n, k, p), "vs_lru") / 100
            for p in [
                "baseline",
                "cost",
                "paper_ttl",
                "bnow",
                "ema",
                "dist",
                "cost_release",
                "pins_first",
            ]
        ]
        row = f"{n} & {k:,} & {avg(scaled(n, k, 'cost'), 'return_B'):.2f} & "
        rows.append(
            row
            + " & ".join(
                (r"\textbf{" + f"{v:.3f}" + "}" if v == min(vals) else f"{v:.3f}")
                for v in vals
            )
            + r"\\"
        )
    if k != 152736:
        rows.append(r"\addlinespace[2pt]")
(O / "tables" / "normalized.tex").write_text("\n".join(rows) + "\n", encoding="utf8")

sensitivity = read("sensitivity")
f, aa = plt.subplots(1, 2, figsize=(6.49, 1.57), gridspec_kw={"wspace": 0.14})
for i, (ax, u, v, t) in enumerate(
    zip(
        aa,
        ["default", "oldfits_full"],
        ["chunk", "oldfits_chunk"],
        ["Unified fit, 64 sequences", "Earlier fit, 256 sequences"],
    )
):
    setup(
        ax,
        list(range(5)),
        ["SWE-bench 15", "GAIA 30", "Codex 12", "SWE-bench 45", "Codex 36"]
        if not i
        else [""] * 5,
    )
    for j, n in enumerate([15, 30, 12, 45, 36]):
        arr = []
        for mode in (u, v):
            z = sel(sensitivity, group=mode, agents=n)
            assert len(z) == 2
            arr.append(
                gain(
                    sel(z, policy="dist")[0]["mean"],
                    sel(z, policy="paper_ttl")[0]["mean"],
                )
            )
        ax.plot(arr, [j] * 2, lw=1.25, c=gray)
        ax.plot(arr[0], j, "o", color=navy, ms=5)
        ax.plot(arr[1], j, "s", color=rust, ms=4.5)
    ax.set_title(t, pad=5)
    ax.set_xlim(-1, 25)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.axhline(2.5, color="#c6d3da", lw=0.8)
    ax.set_xlabel("Distribution gain over Continuum TTL (%)")
aa[0].legend(
    handles=[key(navy, "o", "Full input"), key(rust, "s", "First chunk")],
    loc="upper center",
    bbox_to_anchor=(0.98, -0.26),
    ncol=2,
    handletextpad=0.2,
)
finish(f, "admission-sensitivity")
render()
