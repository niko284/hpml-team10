# Results log

Each entry states: date, git commit, hardware, model + KV-cache size, workload (trace, source, sessions,
seed, context cap, gap model), load, command, and the path of its run summaries. Versions and checksums are in `docs/DATA.md`.

The pilot below ran on an RTX 5080 with vllm-continuum (vLLM v0.10.2). Later entries come from Google
Cloud GPU / TPU VMs with the team's vLLM fork; their summaries are in `gs://hpml-team10/results/runs/`, and
each run's `run_info.json` records device, image and commits.

**Harness checks (not results):**
- `runs/test_continuum/replay_r1`, `replay_r2`: reproducibility. Two cold runs of the same 4 sessions gave
  identical cache counters and JCT within 0.2%.
- `runs/test_gapmodel`: end-to-end check of `--gap-model` and the run manifests. Its
  `project_git_dirty: true` is a false positive, fixed in commit `298d162`.

## 2026-11-15 — Pilot: vLLM LRU vs. Continuum, RTX 5080 (`runs/pilot/`)

**Purpose:** validate the replay harness under memory pressure. Pilot only — one seed, 16 sessions; not a result to cite.

### Setup
| | |
|---|---|
| Git commit | `aa81ac1` |
| GPU | RTX 5080 16 GB, driver 595.99 |
| Engine | vllm-continuum `316a587` (= vLLM v0.10.2 + Continuum) + `patches/continuum-client-func-call.patch` |
| Model | Qwen/Qwen3-4B bf16, `--max-model-len 16384 --gpu-memory-utilization 0.90`, prefix caching on |
| KV cache | 4.93 GiB = 35,888 tokens (block size 16) |
| Policies | baseline = vLLM LRU; continuum = `--scheduling-policy continuum` (fixed 2 s TTL) |
| Workload | LMCache Agentic Traces (content sha256 `facf97c7…`), SWE-bench only, 16 sessions (seed 0), sessions truncated before the first turn with prompt+output > 16,384 tokens → 188 turns (11.75/session); recorded `pre_gap` (time-scale 1.0); recorded `output_length`, `ignore_eos` |
| Load | closed loop, 2 / 4 / 6 concurrent sessions; fresh server per run, prefix cache reset after warmup |
| Command | `scripts/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384` |

### Results
```
conc policy      JCT mean  JCT p90  svc mean  TTFT p90    hit  ideal reuse eff prefill amp preempt fail
   2 baseline       42.04    78.94     28.46     0.287  93.5%  93.6%     0.999        1.02       0    0
   2 continuum      42.03    78.83     28.45     0.273  93.5%  93.6%     0.999        1.02       0    0  JCT -0.0%
   4 baseline       52.18   103.40     38.60     1.309  89.5%  93.6%     0.956        1.66       3    0
   4 continuum      52.43   100.74     38.85     0.797  91.5%  93.6%     0.977        1.33       9    0  JCT +0.5%
   6 baseline       79.62   171.60     66.04     5.312  75.5%  93.6%     0.807        3.85      57    0
   6 continuum      69.92   142.35     56.34     4.406  90.8%  93.6%     0.970        1.44      19    0  JCT -12.2%
```
Columns: JCT = session start → last token (s), includes tool gaps; svc = JCT minus tool gaps; hit = cached / prompt tokens;
ideal = hit rate of a never-evicting cache shared by all sessions; reuse eff = hit / ideal; prefill amp = prefill tokens
computed / prefill a never-evicting cache would compute; preempt = vLLM `num_preemptions` (running requests kicked out
for lack of KV blocks).

### Observations
- **No pressure (c=2):** identical, as expected — both reach the oracle hit rate. Continuum pinned 152 times with no effect.
- **Mild (c=4):** Continuum keeps more cache (prefill amp 1.66× → 1.33×, TTFT p90 1.31 s → 0.80 s) but JCT is unchanged; it
  pays with more preemptions (3 → 9) since pinned blocks are unavailable to running requests.
- **Heavy (c=6):** LRU loses a fifth of the reusable prefix (reuse eff 0.81, 3.85× the necessary prefill, 57 preemptions).
  Continuum holds 0.97 reuse, 1.44× prefill, 19 preemptions → **JCT −12.2% mean, −17% p90**.
- Direction matches the Continuum paper (gains grow with load); magnitude unverified until more seeds/sessions.
- **Mechanism (per-turn):** at c=6, LRU lost >256 reusable tokens on 94/172 continuation turns (405k tokens),
  88 of them after a tool gap ≤ 2 s — exactly what the 2 s TTL covers. Continuum: 14 turns, 63k tokens.
  95% of pilot gaps are ≤ 2 s, so on SWE-bench Continuum ≈ "pin every paused agent for 2 s".
- **Cost of pinning (suggestive):** decode time per output token on cache-hit turns rose 0.020 → 0.029 s at c=6
  (0.019 → 0.021 at c=4), and preemptions rose at c=4 (3 → 9): pinned blocks squeeze running requests.
- Tool gaps are 17–32% of JCT here; SWE-bench gaps (median 0.70 s, p95 2.27 s) mostly fit inside the fixed 2 s TTL.

### Caveats
- n = 16 sessions, 1 seed, no error bars; c=4 difference (+0.5%) is within noise.
- 16k context cap keeps ~9–12 turns/session vs. a median ~30 at 32k; long-context behavior untested.
- Continuum's TTL keys on our extracted tool names (`cd`, `ls`, `str_replace_editor:view`, …), mirroring its parser.
- Generated tokens are filler (`ignore_eos`), so outputs never prefix-match the next turn; the oracle accounts for this.

### Raw data
Summaries (in git): `runs/pilot/<policy>_c<N>/replay/summary.json`. The per-request and per-session logs
and Continuum timelines behind the per-turn analysis are kept locally, not in the repo. This run predates
`server_info.json`; its hardware is listed above and in `docs/DATA.md`.
