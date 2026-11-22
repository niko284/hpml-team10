# Handoff: state of the project for the midpoint report

Everything below is in this repo (main) and in the vLLM fork; numbers come from `plots/*/summary.md`.
If you are working with Claude Code, point it at this file, `bench/EXPERIMENTS.md` and `plots/`.

## The question

Continuum (arXiv 2511.02230) keeps an agent's KV cache pinned in GPU memory for a while (a TTL) when
the agent goes off to run a tool, so the next turn doesn't recompute its whole prompt. The paper
chooses the TTL from a cost model (Eq. 2) whose hardware term, Prefill-Reload (time to recompute an
evicted cache), is profiled per chip; it was only evaluated on NVIDIA GPUs (A100/H100/B200). Our
proposal: is that design GPU-shaped, and how does it behave on a TPU?

Framing we settled on (after the data): Continuum does **not** "perform poorly" on TPU; it helps on
both chips. But its benefit and its chosen TTLs depend strongly on the chip's recompute cost, and the
paper's cost model leaves TPU-specific structure on the table. "Miscalibrated for TPU", not "broken".

## What we built

- **vLLM fork** (github.com/niko284/vllm, branch `team10`, on vLLM 7b77ed5 = the version in the
  `vllm/vllm-tpu:v0.33.0` image). Continuum ported from the public implementation
  (Hanchenli/vllm-continuum, vLLM 0.10.2) into vLLM's v1 scheduler. The scheduler is
  hardware-agnostic, so the exact same policy code runs on TPU and GPU. Details: `CONTINUUM_PORT.md` in
  the fork.
  - Commit 14a9c2d: the public implementation (a **fixed 2 s TTL**; the public code never implemented
    the paper's cost model).
  - Commit 9192474: our implementation of the **paper's cost-based TTL** (Eq. 2):
    τ* = argmax_τ P(τ, f)·(𝒯·η + Prefill-Reload(r)) − τ, with Prefill-Reload a quadratic fitted to a
    per-chip profile. Selected with `--additional-config '{"continuum":{"ttl":"cost",...}}'`; the
    default stays static 2 s. 64 unit tests. Nobody had published an implementation of this rule.
- **This repo**: one codebase for both platforms. `infra/` creates TPU (v5e) and GPU (L4) VMs on GCP,
  ships the code via GCS, builds the GPU image from vLLM's wheel plus our fork. `bench/` replays agent
  traces against a server, sweeps policies, and profiles prefill. `plots/make_plots.py` makes every
  figure from `results/runs/`.

## Setup (what makes the comparison fair)

- Model Qwen3-4B; trace: SWE-bench agent sessions from LMCache Agentic Traces (pre-tokenized), replayed
  closed-loop with original output lengths. 48 sessions per run at 8/12/16 concurrent agents (16
  sessions at 2/4/6).
- **Same KV cache on both chips: 1,591 blocks × 32 tokens = 50,912 tokens**, so memory pressure is
  identical and only the hardware's speed/cost structure differs. All results are compared to LRU
  (vLLM's default prefix caching) **on the same chip**, because the L4 is ~2.3–2.8× slower overall.
- Tool gaps (time the agent spends in a tool): regime A = as recorded in the trace (median 0.7 s,
  ~3% > 2 s); regime B = real tool latencies from TraceLab (Claude Code / Codex users), resampled per
  tool type and capped at 60 s (26% > 2 s). B is the realistic, heavy-tailed case.
- Metrics: job completion time (JCT, mean / p90), TTFT, prefix-cache hit rate (93.6% = never-evict
  ideal), prefill amplification (prefill recomputed ÷ minimum possible; 1× = no waste), preemptions.

## Results

### Experiment 1: does Continuum's fixed 2 s TTL help on both chips? (`plots/exp1_static_ttl/`)

Mean JCT vs. LRU on the same chip:

| Agents | TPU v5e | GPU L4 |
|---|---|---|
| 2 / 4 / 6 | ~0% (no memory pressure yet) | ~0% / ~0% / −2% |
| 8 | −10.7% | −17.6% |
| 12 | −18.2% | −26.8% |
| 16 | −20.4% | −26.4% |

At the same memory pressure (LRU's hit rate falls to ~59% at 12–16 agents on both), Continuum cuts
prefill amplification from ~6.5× to ~1.5× **on both chips**, at the cost of ~3× more preemptions. But
the same avoided recompute saves more time on the GPU, because recompute is relatively more
expensive there. Figures: `fig_continuum_gain` (main one), `fig_jct`, `fig_prefill_amplification`,
`fig_cache_hit`, `fig_preemptions`.

### Recompute cost per chip (`plots/profiles/`)

Measured with `bench/profile.sh` on an idle server: prefill time for a cold prompt of L tokens.

| Tokens | TPU v5e | GPU L4 |
|---|---|---|
| ~2,300 | 0.12 s | 0.38 s |
| ~8,400 | 0.53 s | ~1.7 s |
| ~14,600 | 1.08 s | 3.45 s |

Recompute is ~3× cheaper on the v5e. The paper's quadratic fits the L4 to within 5%. On the v5e it
fits within 12%, but the leftover error is a regular **sawtooth every 2,048 tokens (±20 ms)**,
presumably from the TPU's fixed-size padded prefill chunks; the quadratic can't represent it.
Figure: `fig_prefill_cost` (and `fig_prefill_warm`: new tokens on top of a cached prefix).

### Experiment 2: does the paper's cost model beat the 2 s TTL, and on which chip? (`plots/exp2_cost_ttl/`)

Three policies (LRU, static 2 s, cost-based), both Continuum policies with the same warm tool-latency
history from trace sessions not used in the measured runs. Cost − static, in points of mean JCT
relative to the chip's LRU (negative = cost model better):

| | A, 8 agents | A, 12 | A, 16 | B, 12 | B, 16 |
|---|---|---|---|---|---|
| TPU v5e | −1.6 | −0.2 | −2.0 | −1.7 | −4.1 |
| GPU L4 | −0.9 | −0.9 | −0.7 | −5.2 | −7.9 |

- The cost model never loses to the 2 s TTL. In regime A nearly all gaps fit in 2 s anyway, so they
  tie (within noise).
- In regime B it helps on both chips, **about twice as much on the GPU**. At 16 agents vs. LRU:
  L4 −24% (cost) vs. −16% (static); v5e −15% vs. −11%.
- Why (`fig_ttl_choices`): the same rule, fed each chip's profile, picks a median TTL of 0.5 s (up to
  3.7 s) on the L4 but 0.2 s (never above 0.4 s) on the v5e. With cheap recompute, holding memory is
  rarely worth it on the TPU, so the rule mostly gives up pinning there.

Figures: `fig_cost_vs_static` (the key one), `fig_ttl_choices`, `fig_jct`, `fig_prefill_amplification`,
`fig_preemptions`. Full table with p90, TTFT, hit rate: `plots/exp2_cost_ttl/summary.md`.

## Story for the midpoint report

1. Continuum's idea transfers to TPU: same memory pressure, same recompute savings (exp. 1).
2. Its payoff is hardware-dependent: smaller on the TPU because recompute is ~3× cheaper (exp. 1 +
   profiles).
3. The paper's own cost model, calibrated per chip, already adapts: it beats the fixed TTL more on the
   GPU and chooses much shorter TTLs on the TPU (exp. 2).
4. But it models the hardware as a smooth quadratic, and the TPU's recompute curve isn't one
   (2,048-token steps). That, plus a memory-pressure term the paper cancels out, motivates the next
   step: a TPU-aware cost model.

## Deviations from the proposal and limitations (say these in the report)

- **L4 vs. v5e** instead of A100 vs. v6e: A100 quota was denied; v6e capacity never became available.
  The L4 is a weaker GPU than an A100; the matched KV cache keeps the comparison about the policy.
- One seed per configuration; differences under ~2 points (all of regime A in exp. 2) are within
  noise. Regime B's 4–8 point gaps are the result to lean on.
- Regime B gaps are capped at 60 s (the uncapped TraceLab mean is 182 s per call).
- Replayed outputs are filler tokens (lengths match the trace), so tool names come from the trace
  rather than parsed model output.
- Our reading of a few under-specified parts of Eq. 2 (cold start, how 𝒯 and η are estimated
  online) is documented in the fork's `CONTINUUM_PORT.md`.

## Next steps (not started)

- TPU-aware cost model: step-shaped Prefill-Reload from the profile, plus a memory-pressure term.
- More seeds (at least for regime B), and possibly v6e if capacity appears.

## Where things are

| What | Where |
|---|---|
| Experiment design + results | `bench/EXPERIMENTS.md` |
| Figures + tables | `plots/exp1_static_ttl/`, `plots/profiles/`, `plots/exp2_cost_ttl/` (png + pdf, `summary.md` each) |
| Regenerate figures | `uv run --with matplotlib python plots/make_plots.py` |
| Per-run data (summaries, run info, Continuum timelines) | `results/runs/<sweep>/<policy>_c<agents>/`; full logs in `gs://hpml-team10/results/` (`plots/fetch_results.sh`) |
| Sweeps | exp. 1: `pilot`, `pilot_load` (v5e), `l4_pilot`, `l4_pilot_load`; exp. 2: `{v5e,l4}_cost_trace`, `{v5e,l4}_cost_tracelab`; profiles: `profile_v5litepod-1`, `profile_nvidia-l4` |
| Continuum code | fork `team10` branch: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/estimate_with_func.py`, `CONTINUUM_PORT.md` |
| Running things on GCP | `README.md` (machines, `infra/up.sh`, `AUTORUN`) |
