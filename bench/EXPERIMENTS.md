# Experiments

All runs: Qwen3-4B, the team10 vLLM fork, SWE-bench sessions from LMCache Agentic Traces (pre-tokenized,
content sha256 `facf97c7…`), replayed closed-loop with the original output lengths. TPU v5e
(`v5litepod-1`) and GPU L4 run with the **same KV cache: 1,591 blocks × 32 tokens = 50,912 tokens**
(`--block-size 32 --num-gpu-blocks-override 1591`), so memory pressure is identical and differences
come from the hardware's speed and cost structure. Fresh server per run; prefix cache reset after a
warm-up request. Results compare each policy with LRU **on the same platform** (the chips differ ~2.5×
in absolute speed).

## Experiment 1: does Continuum's 2 s TTL help on both platforms? (done)

| | |
|---|---|
| Policies | LRU (vLLM prefix caching), Continuum static 2 s TTL (public implementation, cold estimator) |
| Load | 2/4/6 agents × 16 sessions (`pilot`), 8/12/16 agents × 48 sessions (`pilot_load`) |
| Tool gaps | recorded in the trace (p50 0.70 s, ~3% > 2 s) |
| Sweeps | `pilot`, `pilot_load` (v5e); `l4_pilot`, `l4_pilot_load` (L4) |

Finding: Continuum cuts prefill recompute from ~6.5× to ~1.5× of the minimum on both chips at the same
memory pressure, but saves more time on the L4 (−26/−27% mean JCT at 12/16 agents) than on the
v5e (−18/−20%): avoided recompute is worth less where prefill is relatively cheaper.

## Experiment 2: does the paper's cost model improve on the fixed TTL, and on which chip? (done)

**Question.** The Continuum paper chooses each TTL from a cost model (Eq. 2) whose hardware term,
Prefill-Reload, is profiled per hardware and fitted as a smooth quadratic, and whose memory cost
cancels out. Does that rule beat the fixed 2 s TTL, and is its gain larger on the GPU than on the TPU
(as experiment 1 suggests a GPU-shaped cost model would)?

| | |
|---|---|
| Policies | LRU; Continuum static 2 s TTL; Continuum cost-based TTL (paper's Eq. 2, `ttl: "cost"`) |
| Hardware term | per-chip prefill profile from `bench/profile.sh` (`gs://hpml-team10/profiles/<accelerator>.json`), quadratic fit as in the paper |
| Estimator state | **warm**: tool-latency history from the ~440 trace sessions the measured 48 never use (`bench/data/tool_history/`, `build_tool_history.py`). The paper's rule leaves cold start only after K = 100 calls of a tool; with a warm history 96% of measured tool calls are past it. Both Continuum policies get the same history (static also uses it: it skips tools whose mean latency > 2 s). |
| A: recorded gaps | 12/16/8 agents × 48 sessions; static + cost (LRU from `pilot_load`, unaffected by history) |
| B: TraceLab gaps | 12/16 agents × 48 sessions; LRU + static + cost. Real tool latencies (Claude Code / Codex users, TraceLab v0.0.1) resampled per tool kind, gap seed 0, capped at 60 s (uncapped mean is 182 s per call); 26% of gaps > 2 s, so the TTL choice matters |
| Sweeps | `v5e_cost_trace`, `v5e_cost_tracelab`, `l4_cost_trace`, `l4_cost_tracelab` |
| Script | `bench/exp_cost.sh` (one VM per platform, `AUTORUN=bench/exp_cost.sh`) |

**Readouts** (per platform, relative to that platform's LRU): mean / p90 JCT, TTFT p90, prefill
amplification, preemptions; plus the TTLs the cost rule chose (Continuum timeline,
`scheduler_timestamps`). The central comparison: (cost − static) on L4 vs. on v5e.

**Expected if the paper's model is GPU-shaped:** cost ≥ static on both in regime B (it can decline to
pin long tools and pin short ones longer), with a larger improvement on the L4; regime A changes little
(almost every gap fits in 2 s already).

**Limitations to state:** one seed per configuration; gaps capped at 60 s; replay outputs are filler
tokens (`ignore_eos`), so tool names come from the trace (`this_func_call`) rather than parsed output;
L4 ↔ v5e rather than the proposal's A100 ↔ v6e (A100 quota denied, v6e capacity unavailable).

Not in this experiment: a TPU-aware cost model (next step), offloading policies, more seeds.

**Result** (plots/exp2_cost_ttl/; mean JCT, cost − static, in points of the platform's LRU):

| | A, 8 agents | A, 12 | A, 16 | B, 12 | B, 16 |
|---|---|---|---|---|---|
| TPU v5e | −1.6 | −0.2 | −2.0 | −1.7 | −4.1 |
| GPU L4 | −0.9 | −0.9 | −0.7 | −5.2 | −7.9 |

The cost rule never loses to the 2 s TTL. With recorded gaps (A) the two are within noise on both chips.
With heavy-tailed gaps (B) it helps on both, about twice as much on the L4 (−24% vs. LRU at 16 agents,
against −16% for the static TTL) as on the v5e (−15% vs. −11%). The chosen TTLs show why: the same
rule, fed each chip's measured Prefill-Reload, picks a median 0.5 s (up to 3.7 s) on the L4 but
0.2 s (never above 0.4 s) on the v5e, where recompute is ~3× cheaper (8k tokens: 0.53 s vs. ~1.7 s).
Hold cost and the queueing term dominate the v5e's benefit. The v5e's prefill curve also has a
2,048-token sawtooth (±20 ms) that the quadratic ignores (plots/profiles/).

## Step 1: sanity checks and run-to-run noise (final-results plan)

**Checks on experiments 1–2** (`plots/sanity_check.py`): every Continuum run makes ~450 pin decisions;
35/488 are `no_tool` (the trace's turns without a tool call), so the replayer sends `this_func_call`.
The cost rule falls back to all tools' history 18 times per run (`ttl_source: global`), never to
`default`. Its TTLs on the v5e: median 0.19–0.25 s, max 0.38 s with TraceLab gaps, but median 0.75 s
with recorded gaps. With TraceLab gaps the static rule pins only 123 of 488 turns (330 skipped
because the tool's mean latency is over 2 s), so "2 s TTL" there is mostly scheduling already. No
compiles after engine init in any run. One request lost to a client keep-alive race in both
`v5e_cost_trace/*_c16` runs (1 of 537); `replay.py` now retries it.

**Noise** (`bench/exp_noise.sh`, sweeps `<device>_noise_r1..3`): experiment 2's 16-agent TraceLab
cell (LRU, static 2 s, cost) repeated 3× with identical settings, repetitions interleaved. The spread
of each policy's Δ JCT vs. LRU sets what counts as a real difference in steps 2–3.

## Steps 2–3: pinning vs. scheduling, and memory pressure (`bench/exp_final.sh`)

Fork commit 3df08b70 or later (`queue`, `pin_release`, `hold_cost` in CONTINUUM_PORT.md); defaults
are unchanged from experiment 2. The scheduler now logs the resolved `async_scheduling`.

**Trimmed plan** (what runs; the handoff's full grid, ~22 h on v5e + ~17 h on L4, is `FULL=1`).
Every cell is 16 agents with TraceLab gaps (B), where the TTL choice and memory pressure matter.
Sweeps `<device>_final_r<k>_B`; on the v5e, LRU / 2 s / cost come from the noise sweeps
`v5e_noise_r<k>` (same cell and settings, fork 9192474, whose defaults behave identically).

| Policy (`sweep.sh` name) | Queue order | Hold time | v5e (3 reps) | L4 (2 reps) |
|---|---|---|---|---|
| LRU (`baseline`) | stock FCFS | 0 | noise runs | ✓ |
| TTL 0 (`continuum-ttl0`) | job-level FCFS | 0 | ✓ | ✓ |
| 2 s (`continuum`) | job-level FCFS | 2 s (0 if the tool's mean > 2 s) | noise runs | exp. 2 (1 run) |
| cost (`continuum-cost`) | job-level FCFS | Eq. 2 | noise runs | ✓ |
| pin only (`continuum-pinonly`) | stock FCFS | 2 s | ✓ | – |
| TTL 0.5 s (`continuum-ttl0.5`) | job-level FCFS | 0.5 s (also the cutoff) | ✓ | – |
| cost + pressure (`continuum-cost-pressure`) | job-level FCFS | Eq. 2, holding rate max(1, odds(u)/odds(0.8)) | ✓ | – |
| cost + release (`continuum-cost-release`) | job-level FCFS | Eq. 2, pins released before preempting | ✓ | – |

Dropped from the handoff's plan for time: 8 and 24 agents, recorded gaps (A), the rest of the fixed
TTL sweep (0.25 / 1 / 4 s), pin only and the sweep on the L4, a third L4 repetition.

Caveats fixed in advance:
- TTL 0 and pin only keep Continuum's preemption victim (running request of the latest-arriving
  job), not stock vLLM's (last scheduled). So "TTL 0" = Continuum's queue order + its victim choice.
- With TraceLab gaps the 2 s rule already pins only ~25% of turns (step 1), so "2 s" here is close
  to TTL 0 by construction. `static_ttl` is also the mean-latency cutoff, so TTL 0.5 s skips tools
  whose mean is over 0.5 s.
- `pressure_pivot` 0.8 was chosen from experiment 2's logs (median KV usage 82–93% at 16 agents),
  not from these runs.
- Why "cost + release" was added: under Continuum a pin is released for a running request only
  when at most one request runs, so with 2+ running, held memory becomes preemptions. A pressure
  term only shortens future pins; releasing frees memory when it runs out.

**Predictions** (written before any step 2–3 run; mean JCT vs. the chip's LRU):
1. v5e: TTL 0 keeps more than half of the cost rule's gain over LRU. L4: less than half.
2. v5e: TTL 0.5 s does at least as well as the 2 s TTL.
3. v5e: pin only is closer to LRU than TTL 0 is.
4. v5e: cost + pressure has fewer preemptions than cost and never loses to it by more than step 1's
   noise.
5. v5e: cost + release has the fewest preemptions of the Continuum variants, and matches or beats
   cost + pressure on mean JCT.
