# HPML Final Project: Batch-Aware KV Cache Retention for LLM Agents

COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026

Instructor · Dr. Kaoutar El Maghraoui

[Experiment dashboard](https://niko284.github.io/hpml-team10/) · [Reproduce the headline result](#66-quickstart-headline-result) · [Matched workload](docs/MATCHED.md) · [Simulation design](docs/SCALING32.md)

## Team Information

**Team 10**

| Member | UNI | GitHub | Area |
| --- | --- | --- | --- |
| Edward Zhang | cz2874 | [@Edwardzzz-c](https://github.com/Edwardzzz-c) | Batch-aware policies, simulator and earlier scheduler experiments |
| Nikolaos Balassis | nb3258 | [@niko284](https://github.com/niko284) | Unified scheduler, pin release, hardware campaign and scaling experiments |
| Zoe Li | wl3019 | [@Zoeooeo](https://github.com/Zoeooeo) | A100 calibration, validation and Codex hardware measurements |
| Radoslav Kolev | rtk2128 | [@Radyko](https://github.com/Radyko) | Continuum background and experimental setup presentation |

### Contribution Statements

- **Edward Zhang** — Developed the core methods for batch-aware KV cache retention policies and created the simulator. Conducted preliminary hardware and simulation experiments to validate the proposed methods. [Earlier scheduler experiments](results/dashboard/recent_table.csv)
- **Nikolaos Balassis** — Unified the GPU and TPU scheduler and implemented pins-first release. Ran [matched hardware benchmarks](docs/MATCHED.md) and [simulations varying agent count and KV cache capacity](docs/SCALING32.md).
- **Zoe Li** — Ran the A100 hardware experiments on Colab, including Codex and a 56-agent GAIA comparison, which showed Lazy Release helps most when tool calls are long. Ran the earlier zero-TTL ablation separating pinning from scheduling. [A100 archive](docs/CAMPAIGN.md#a100-hardware)
- **Radoslav Kolev** — Worked alongside Niko to implement Continuum Cost model TTL on GPU and TPU. Designed the experiments to investigate original question of porting Continuum to TPU. [Experiment setup](#2-model-and-setup)

## Submission Links

| Item | Location |
| --- | --- |
| GitHub repository | [niko284/hpml-team10](https://github.com/niko284/hpml-team10) |
| Experiment tracking | [Public dashboard](https://niko284.github.io/hpml-team10/) · [Static export](results/dashboard/) |
| Final report | [Report PDF](deliverables/Team10_HPML_Final_Report.pdf) · [Supplement](docs/paper/supplement.pdf) · [LaTeX](docs/paper/) |
| Final presentation | [Slides PDF](deliverables/Team10_HPML_Final_Presentation.pdf) · [Editable deck](docs/paper/Team10_HPML_Final_Presentation.pptx) |

## 1. Problem Statement

We study inference for agents that alternate between language model requests and tool calls. The prompt grows over a session, so a returning agent can reuse the key-value (KV) cache from its previous turn. Pinning that cache occupies memory while the tool runs, and evicting it can force a new prefill alongside other requests. We measure how retention and release policies affect the time it takes each agent to finish its entire job.

## 2. Model and Setup

| Component | Configuration |
| --- | --- |
| Model | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c), BF16, replayed output lengths |
| Serving | vLLM upstream `7b77ed581` plus [Team 10's scheduler patch](patches/team10.patch), build `3f1bb0be1df12b821f086cd89e34bddd1382301a`. [Pinned GPU and TPU images](infra/common.sh) and [Colab packages](colab/constraints.txt) |
| Hardware | Single NVIDIA L4 (24 GB), NVIDIA A100-SXM4 (40 GB), TPU v5e-1 (16 GB) or TPU v6e-1 (32 GB) per server |
| Matched hardware workload | [48 SWE-bench sessions, 536 requests, 16 concurrent agents](docs/MATCHED.md). Session and gap seeds 0, TraceLab gaps capped at 60 s, 16,384-token context, 1,591 shared blocks of 32 tokens, full-input admission |
| Other workloads | [A100 Codex hardware](results/a100_codex/) and [32K simulations](docs/SCALING32.md) on SWE-bench, GAIA and Codex. Earlier runs also include WildClaw and the RTX 5080 profile |
| Simulator | [CPU replay](bench/scripts/sim/simulate.py) runs the scheduler with a fitted step-time model. Simulated values are predictions. The same prompt order and tool delays are reused within matched comparisons |

### Trace sources

| Source | Contents | License and provenance |
| --- | --- | --- |
| [LMCache Agentic Traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces/tree/6e043b9e89865df3aec19fd5679286b683bfd70e) | 767 sessions across SWE-bench, GAIA and WildClaw | CC BY 4.0 · [Data checksums](bench/docs/DATA.md) |
| [TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab) | Tool durations sampled from the [derived gap model](bench/data/gap_models/tracelab_claude_v0.0.1.json) | CC BY 4.0 · [Preparation](bench/scripts/build_gap_model.py) |
| [Inferact Codex SWE-bench Pro](https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces/tree/0d52ae8c75738117be9e58c7071bd9a5b43ff78f) | 610 trials before filtering | MIT · [Trace conversion](bench/scripts/prepare_codex.py) |

## 3. Baseline, Bottleneck and Optimizations

**Baseline.** The request-level first-come, first-served scheduler uses LRU prefix caching. Its [mean job completion time](results/dashboard/hardware_means.csv) on the L4 was 526.8 s. The second comparison uses cost-based Continuum TTL as the reference, keeping job ordering fixed when comparing timers.

**Bottleneck.** The shared KV budget was 50,912 tokens. [Live demand](results/studies/running.csv) averaged 2.67–3.29 times this budget across the matched hardware runs. Demand includes paused sessions whose prefixes may already have been evicted. The scheduler's running count at a tool return estimates batch size B and can include requests in prefill.

| Hypothesis from the study | Change | Expected direction | Measurement |
| --- | --- | --- | --- |
| Returning agents can reuse a protected prefix | Continuum TTL and job-level ordering | Reduce mean JCT against LRU | [4.7–21.8% lower on four devices](results/dashboard/hardware_means.csv) |
| Reloading a prefix can delay other decodes | Estimate B using the current count, moving average or distribution | Reduce mean JCT against Continuum TTL | [Within 2% of Continuum on hardware](results/dashboard/hardware_means.csv) |
| A paused prefix can be released before interrupting a running request | Keep the timer and release pins first | Reduce preemptions | [61 to 27 across three v5e replays](results/dashboard/#throughput-and-memory) |
| An allocation failure provides a new opportunity to decide which pin to release | Lazy Release scores residual tool time against reload cost | Reduce mean JCT under contention | [1.6–4.8% higher than Continuum at 16 agents on hardware](results/dashboard/hardware_means.csv) |

The matched log keys `baseline`, `continuum` and `cost` mean LRU, fixed two-second TTL and cost-based Continuum TTL, respectively. `cost_release` is Lazy Release. The earlier `continuum-cost-release` ablation keeps the timer and releases pins before preempting.

## 4. Results Summary

**Headline result.** On [96 hardware replays](results/dashboard/#hardware) of the same SWE-bench workload, Continuum TTL reduced mean job completion time (JCT) by 4.7–21.8% relative to LRU.

| Metric | LRU | Continuum TTL | Change | Evidence |
| --- | ---: | ---: | ---: | --- |
| L4 mean JCT | 526.8 s | 411.9 s | −21.8% | [L4 and TPU measurements](results/matched/measurements.csv) |
| A100 mean JCT | 217.4 s | 195.5 s | −10.1% | [A100 measurements](results/matched/a100/measurements.csv) |
| TPU v5e mean JCT | 172.5 s | 147.7 s | −14.3% | [L4 and TPU measurements](results/matched/measurements.csv) |
| TPU v6e mean JCT | 105.1 s | 100.2 s | −4.7% | [L4 and TPU measurements](results/matched/measurements.csv) |
| L4 throughput | 93.1 sessions/h | 113.4 sessions/h | +20.3 sessions/h | [Derived metrics](results/dashboard/hardware_means.csv) |
| L4 cache hit rate | 60.1% | 84.4% | +24.3 percentage points | [Derived metrics](results/dashboard/hardware_means.csv) |

**Measurement method.** The [replay client](bench/scripts/replay.py) sends a warm-up request, resets the prefix cache and samples server counters before timing. JCT is client wall time from the start of a session to its final response, including tool waits. The client awaits completion before collecting the final counters. Each cell averages three replay means from the same 48 sessions. Percentage changes use unrounded means. Throughput divides total sessions by combined wall time. The [study description](docs/MATCHED.md) identifies ten reused controls counted once each.

![Hardware comparisons with LRU and Continuum TTL as separate references](results/dashboard/figures/hardware-gains.png)

## 5. Repository Structure

```text
bench/                 Replay client, simulator, calibration, tests and trace converters
colab/                 A100 notebook, runner and constraints
configs/               Historical run settings and device timing profiles
deliverables/          Report and presentation PDFs
docs/                  Protocols, paper sources, supplement and editable slides
infra/                 Cloud setup and pinned images
patches/               Scheduler modifications and step logging
results/matched/       72 cloud and 24 Colab hardware measurements
results/studies/       Replay summaries, input signatures and provenance
results/dashboard/     Static dashboard, derived metrics, figures and table fragments
scripts/               Reproduction and report generation entry points
src/                   Measurement validation and aggregation
requirements.txt       Pinned analysis dependencies
LICENSE                MIT for the team's original code
```

## 6. How to Reproduce

### 6.1 Environment

[Section 6.6](#66-quickstart-headline-result) uses the Python standard library only. The following setup also supports regenerating figures. We tested the reporting tools on CPython 3.13.

```bash
git clone https://github.com/niko284/hpml-team10.git
cd hpml-team10
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1`. Fresh accelerator runs require the [serving environment](docs/OPERATIONS.md) or the [A100 Colab environment](colab/README.md). The plotting environment alone does not install vLLM.

### 6.2 Data

All archived metrics needed for the quickstart are under `results/`. Fresh hardware runs need the original model and traces. On an initialized Team 10 VM, prepare the main trace with the pinned dataset revision.

```bash
cd /data/src/hpml-team10
bash bench/prepare_traces.sh
```

For Codex, download `codex_swebenchpro.json` from the revision in Section 2. Run the converter in the tokenizer environment with the file path set in `CODEX_JSON`.

```bash
python -I bench/scripts/prepare_codex.py --data "$CODEX_JSON" \
  --tokenizer Qwen/Qwen3-4B --out data/processed/qwen3/codex.jsonl.gz
```

The repo excludes private per-turn logs, pretokenized conversations, Google Drive archives and model weights.

### 6.3 Baseline and Optimized Runs

Preview the L4 comparison without provisioning hardware. The planner skips previously verified slots, so a complete index returns an empty list.

```bash
python bench/scripts/matched.py l4 --rounds 1 --policies baseline cost
```

For new runs follow the [calibration, fresh prefix and audit procedure](docs/MATCHED.md#shared-procedure), using a separate experiment index. The [Colab A100 notebook](colab/README.md) requires its private input bundle. The [simulation sweep](docs/SCALING32.md) requires patched CPU vLLM, device fits and prepared traces. The [archived device profiles](results/studies/settings.csv) describe a separate experiment.

### 6.4 Evaluation

```bash
python scripts/rebuild.py
```

This checks workload alignment, recomputes matched hardware metrics and seed-paired gains, and regenerates the [interactive static dashboard](results/dashboard/index.html), [quantitative figures](results/dashboard/figures/) and [table fragments](results/dashboard/tables/). It uses archived measurements and launches no cloud resources.

Run `python -m unittest discover -s bench/tests` for the campaign, calibration, replay and scaling tests. They use a local mock server and require `aiohttp`.

### 6.5 Profiling

The [step logging patch](patches/step_log.patch) records scheduling, forward execution and state updates for the timing fit. For a fresh calibration on a step-logging worker, set `device` to `l4`, `v5e` or `v6e` and `prefix` to a unique run name.

```bash
source /etc/team10.env
export ACCELERATOR
python3 bench/scripts/matched.py "$device" --calibrate "$prefix"
```

See [calibration procedure](docs/MATCHED.md#shared-procedure), [fit inputs](results/studies/calibration_16k.csv) and [prediction errors](results/dashboard/validation16.csv). The calibration uses different SWE-bench sessions from the timed hardware study.

### 6.6 Quickstart: Headline Result

Run this from the repo root with Python 3.10 or newer. It takes a few seconds on a CPU and requires no GPU, credentials, model download or network access.

```bash
python scripts/reproduce.py
```

The command checks all 96 workload records against the hardware index and prints the LRU and Continuum TTL means, relative reductions and throughput. It should report 51,456 requests and zero failures. This reproduces the aggregation from the archived experiments. No training checkpoint is needed.

## 7. Experiment Tracking

- [Interactive dashboard](https://niko284.github.io/hpml-team10/) and [static GitHub export](results/dashboard/) with hardware, validation, scaling and earlier scheduler views.
- [Tagged hardware results](results/dashboard/hardware_means.csv) use `baseline` for LRU, `reference` for Continuum TTL and `variant` for the other policies.
- [Run inventory](results/studies/repository_inventory.csv) preserves source paths, revisions and summary hashes. [Excluded records](results/dashboard/failed_records.csv) include replays reporting failed requests.
- [Scaling results](results/dashboard/scaling_means.csv) give seed means, ranges and both comparison baselines. The [sweep](results/studies/scaling.csv) contains 3,960 CPU simulations. Hardware and simulation results are reported separately.

## 8. Correctness, Trade-offs and Observations

The [hardware protocol](docs/MATCHED.md) compares six greedy outputs against a same-device baseline before timing new policies, requiring exact token equality. The [workload checks](results/studies/workload_check.csv) record session order and a digest over the session, turn, input and output lengths, tool and gap. The fixed-length replay measures serving behavior. It does not measure SWE-bench task accuracy.

- At 16 hardware agents the [mean running count at return](results/dashboard/hardware_means.csv) under Continuum TTL ranged from 4.36 to 6.02. The running count can include prefill.
- In the [extended simulation](results/dashboard/#concurrency), raising the agent limit from 16 to 48 at a fixed 50,912 tokens changed the mean running count from 2.27 to 2.42. With 152,736 tokens at 48 agents it reached 9.31. These replays used different sessions and a larger context limit than the hardware study.
- The [v5e pins-first control](results/dashboard/#throughput-and-memory) reduced preemptions by 55.7%. Mean JCT rose from 147.74 to 148.79 s while the average p90 fell from 277.25 to 268.36 s.
- The [matched simulator validation](results/dashboard/#simulator-validation) gave 3.92% mean absolute percentage error over 32 hardware-policy pairs. The direction of small batch-aware TTL differences agreed in four of twelve comparisons. The largest simulated loads lack equivalent eight-policy hardware validation.

![Three-by-three capacity and concurrency experiment on the A100 and v6e timing models](results/dashboard/figures/scaling-grid.png)

## 9. AI Use Disclosure

Yes. ChatGPT (Codex) assisted with experiment scripts and debugging, run reconciliation, quantitative analysis, plotting, and drafting and revising parts of the report, including the results and interpretation. Automated checks compared the reported metrics with archived runs and regenerated the tables and figures.

## 10. License and Citation

The [MIT License](LICENSE) covers Team 10’s original code. Third-party code, model weights and datasets retain their own terms. Section 2 links to the data sources.

```bibtex
@misc{team102026hpml,
  title  = {Batch-Aware {KV} Cache Retention for {LLM} Agents},
  author = {Zhang, Edward and Balassis, Nikolaos and Li, Zoe and Kolev, Radoslav},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/niko284/hpml-team10}
}
```

**Contact** — [Open a GitHub issue](https://github.com/niko284/hpml-team10/issues).
