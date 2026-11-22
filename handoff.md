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

Recompute is ~3× cheaper on the v5e. Both chips are close to quadratic overall: attention makes each
later prefill chunk cost more, which dominates. The quadratic fits the L4 within 5%. The v5e has a
**fine staircase on top**: time added per extra 256 tokens repeats every 2,048 tokens (a ~45–52 ms
jump at +1,024→1,280 tokens into each block, 2–11 ms elsewhere). This is consistent with chunked
prefill where only the last, partial chunk is padded to a compiled shape (the 2,048-token chunk size
fits the data; not confirmed from the config). The quadratic misses it by at most ±20 ms, only ~2–3%
of a typical 0.8 s recompute: real, but too small to change TTL decisions. **On this data the v5e
differs from the L4 in how cheap recompute is (~3×), not in its shape.**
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
4. What's left for a TPU-aware model is probably not the prefill curve's shape (the staircase is
   small) but where the TPU's gain comes from and memory pressure; see "Toward a TPU-aware model".

## Toward a TPU-aware model: where the biggest gains probably are

**Does Continuum benefit the L4 more than the v5e?** Yes, in every loaded configuration. Mean JCT vs.
LRU on the same chip:

| | v5e | L4 |
|---|---|---|
| Exp. 1, static 2 s TTL, 12 / 16 agents | −18% / −20% | −27% / −26% |
| Exp. 2 regime B, cost-based TTL, 16 agents | −15% | −24% |

Same mechanism on both (same memory pressure, recompute ~6.5× → ~1.5×), but each avoided recompute is
worth ~3× more time on the L4. One seed each, but the gap is consistent across all loaded runs.

**Candidate directions, ranked by how strongly the data points at them:**

1. **Find out whether the v5e's gain comes from pinning at all** (strongest lead). On the v5e the
   cost rule chose TTLs of only 0.2–0.4 s, while recorded tool gaps have a median of 0.7 s, so most
   pins should expire before the agent returns. Yet in regime A it still kept an 87% hit rate (LRU:
   58%) and matched or beat the 2 s TTL. That suggests most of the v5e's benefit comes from
   Continuum's *scheduling* (returning agents first, whole jobs in order), not from holding memory. An
   ablation with TTL = 0 (regimes A and B, 16 agents; ~1 hour of v5e time) would settle it. If
   confirmed, a TPU-aware design is about admission and ordering, not TTL tuning; a sharper finding.
2. **Make the holding cost depend on memory pressure.** The paper cancels memory out (holding costs a
   flat 1 s per second), but Continuum raises preemptions ~3× (v5e regime B, 16 agents: 21 with the
   cost rule vs. 4 with LRU). A holding cost that rises as free KV blocks run out would pin when
   memory is spare and release under pressure. It matters more on TPUs, whose KV cache is small and
   fixed (v5e: 16 GB HBM).
3. **Model the stepped prefill curve.** Small (±20 ms out of ~0.8 s). Worth a sentence, unlikely to
   change decisions.

**Headroom:** in regime A, Continuum on the v5e is already at ~90% hit rate against a 93.6%
never-evict ideal, so little cache headroom is left. The headroom is in regime B (hit rate 82%,
recompute 2.7×) and in preemptions, so a TPU-aware gain should show up in regime B.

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

- TTL = 0 ablation on the v5e (direction 1 above); its outcome picks the TPU-aware design.
- TPU-aware model: memory-pressure-dependent holding cost and/or scheduling changes (directions 1–2).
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
