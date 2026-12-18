# Team 10 experiment dashboard

**Qwen3-4B · Agent inference · Fall 2026**

[Open the interactive dashboard](https://niko284.github.io/hpml-team10/) · [Paper](../../deliverables/Team10_HPML_Final_Report.pdf) · [Supplement](../../docs/paper/supplement.pdf)

[Hardware](#hardware) · [Simulator validation](#simulator-validation) · [Concurrency](#concurrency) · [Device profiles](#device-profiles) · [Earlier scheduler](#earlier-scheduler) · [Archive](#archive)

This static export opens directly on GitHub. Each section links to the underlying CSVs. The `baseline` tag denotes LRU, `reference` denotes cost-based Continuum TTL, and `variant` denotes another retention policy. Positive gains mean shorter job completion time (JCT). Smaller absolute JCT is better.

## Hardware

**96 timed replays · 51,456 completed requests · 0 failed requests**

All eight policies ran three times per device on the same 48 SWE-bench sessions at 16 concurrent agents. Each replay used a 16,384-token context and 50,912 shared KV tokens.

![Measured mean JCT reductions with separate LRU and Continuum TTL baselines](figures/hardware-gains.png)

### All eight policies

Mean JCT in seconds. Each cell averages three replay means. The first row is the LRU baseline. The log label `continuum` means fixed two-second TTL. The cost-based policy uses `cost`.

| Policy | L4 | A100 | TPU v5e | TPU v6e |
| :--- | ---: | ---: | ---: | ---: |
| LRU | 526.8 | 217.4 | 172.5 | 105.1 |
| Always hold | 538.3 | 328.8 | 191.3 | 127.4 |
| Fixed 2 s | 446.0 | 200.5 | 154.9 | 102.3 |
| Continuum TTL | 411.9 | 195.5 | 147.7 | **100.2** |
| Current B | 411.7 | 199.0 | 148.6 | 100.7 |
| Moving average | **407.3** | **195.4** | **146.0** | 101.4 |
| Distribution | 416.8 | 196.0 | 146.2 | 100.4 |
| Lazy Release | 431.8 | 200.8 | 150.1 | 102.0 |

[Policy means, standard deviations and tags](hardware_means.csv) · [72 L4 and TPU replays](../matched/measurements.csv) · [24 A100 replays](../matched/a100/measurements.csv) · [Run signatures](../studies/workload_check.csv)

### Throughput and memory

Every cell shows LRU → Continuum TTL. Throughput is 144 sessions divided by the combined wall time of three replays in hours. The hit rate averages the three replay-level cache hit rates. Demand includes live prefixes even after eviction, so the demand-to-capacity ratio can exceed one. Preemptions are summed across the three replays.

| Device | Sessions/h | Cache hit rate | KV demand / capacity | Preemptions |
| :--- | ---: | ---: | ---: | ---: |
| L4 | 93.1 → 113.4 | 60.1% → 84.4% | 3.27 → 2.92 | 42 → 80 |
| A100 | 205.3 → 220.9 | 63.6% → 82.9% | 2.97 → 2.76 | 33 → 43 |
| TPU v5e | 263.3 → 300.4 | 65.3% → 82.4% | 3.02 → 2.86 | 28 → 61 |
| TPU v6e | 400.9 → 415.7 | 76.8% → 84.4% | 2.78 → 2.72 | 12 → 15 |

[Running counts and KV demand](../studies/running.csv) · [Indexed hardware records, including calibration and controls](../studies/hardware.csv)

**Pins first on v5e.** The additional `continuum-cost-release` control kept the timer and changed release order. Across three replays, preemptions fell from 61 to 27. Mean JCT moved from 147.74 to 148.79 s. The average of the three replay p90 values moved from 277.25 to 268.36 s. Filter the hardware index for `v5e_final_r1_B`, `v5e_final_r2_B` and `v5e_final_r3_B`. The `cost_release` row of the eight-policy comparison is Lazy Release, a separate algorithm.

**Other hardware workloads.** [A100 Codex](../a100_codex/README.md) uses 27 agents, recorded delays and a single replay per policy. [Earlier GAIA runs](../studies/repository_inventory.csv) use 56 agents. Filter by suite `a100_gaia_full` and exclude records with failed requests. These studies use different inputs and have separate controls.

## Simulator validation

![Observed and predicted return batch, Continuum gain and distribution gain](figures/matched-validation.png)

The 16K check pairs one deterministic prediction with the mean of three hardware replays per common device and policy. Mean absolute percentage error across 32 pairs was **3.92%**. The simulator agreed on the direction of four of twelve small batch-aware TTL differences. B is the running count at a tool return, which can include prefill.

[40 predictions including eight controls](../studies/matched16_sim.csv) · [32 validation pairs](validation16.csv) · [16K calibration runs](../studies/calibration_16k.csv)

![Separate 32K validation errors and preemption changes under pins first](figures/validation-pins.png)

Panel (a) uses [18 held-out timing comparisons](../studies/paired_validation.csv). Panel (b) uses the [device-specific simulations](../studies/profiles.csv). The two panels use separate experiments.

## Concurrency

**3,960 simulated replays · 165 settings · 8 policies · 3 seeds**

The core sweep uses all four device profiles. The extended sweep uses A100 and v6e with longer traces. Each cell below averages 18 device, workload and seed combinations from the extended sweep. Compare columns at fixed KV capacity or follow the diagonal for 3,182 tokens per agent.

![Mean running counts and JCT gains for nine concurrency and capacity combinations](figures/scaling-grid.png)

[All replays](../studies/scaling.csv) · [Means and seed ranges](scaling_means.csv) · [Workload hashes](../studies/workloads.csv) · [Pressure checks](../studies/pressure_controls.csv) · [Experiment design](../../docs/SCALING32.md)

## Device profiles

![A100 controlled cache comparison at 27 or 56 agents with three-seed ranges](figures/a100-capacity.png)

The 32K device study uses the zero-batch column of the cost table as its Continuum reference. The 54 A100 capacity checks reproduce 27 full-budget values from the 405-run study. Those repeats have no extra weight.

[Settings](../studies/settings.csv) · [405 profile runs](../studies/profiles.csv) · [Profile means](profile_means.csv) · [54 capacity checks](../studies/capacity.csv) · [Capacity means](capacity_means.csv)

## Earlier scheduler

![Full A100 simulations under the earlier scheduler and the unified scheduler](figures/archive.png)

Each implementation uses its own Continuum reference. The earlier [continuum_gpu](https://github.com/Edwardzzz-c/continuum_gpu) report sweep includes the RTX 5080 profile and WildClaw checks. It is separate from the L4 hardware runs.

[Earlier report inputs and results](recent_table.csv) · [Paired policy results](original_policy_pairs.csv) · [Release cost variants](figures/scoring.png)

![Admission check sensitivity for five load settings and two timing fits](figures/admission-sensitivity.png)

[Admission comparisons](../studies/admission.csv) · [Detailed checks](../studies/sensitivity.csv) · [45-agent absolute JCT](figures/admission.png)

## Archive

| Scope | Export |
| --- | --- |
| Repository, branch, source path and replay digest | [Summary inventory](../studies/repository_inventory.csv) · [Counts by suite](coverage.csv) |
| Exclusions | [Summary records reporting failed requests](failed_records.csv) |
| Simulation provenance | [Run digests and diagnostic flags](../studies/simulation_inventory.csv) · [Earlier unified sweeps](../studies/simulations.csv) |
| Supporting checks | [Precision tests](../studies/precision_checks.csv) · [Metadata index](../studies/ancillary.csv) |
| Paper artifacts | [Figures](figures/) · [LaTeX table fragments](tables/) |

These exports overlap. The inventories include copies, checks and partial attempts. Their row counts cannot be summed to obtain a count of unique experiments. No training curves apply to this inference study. Uniform GPU utilization and peak device-memory series were unavailable in the archived summaries. The dashboard reports KV demand, cache hits and throughput separately.

Regenerate the interactive page, quantitative figures, tables and derived CSV files with `python scripts/rebuild.py` from the [repository root](../../README.md). The Markdown page is a curated view of the frozen study.

The dashboard runs directly from `index.html` without an application server. The GitHub Pages site serves this directory from the root of the `gh-pages` branch. Run `python scripts/build_dashboard.py` to rebuild the HTML alone from the policy means.
