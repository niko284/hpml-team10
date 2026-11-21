# Agent KV-cache retention benchmark

AI agents alternate between model calls and tool calls. While a tool runs, the serving engine treats the
agent's request as finished, so its KV cache can be evicted (vLLM: LRU). When the agent resumes, its whole
context has to be prefilled again. This repo benchmarks policies that decide whether to **keep, offload or
recompute** a paused agent's KV cache, using replays of real agent traces.

| Policy | Status |
|---|---|
| vLLM prefix caching, LRU eviction (baseline) | ✅ running |
| Continuum: TTL pinning (`--scheduling-policy continuum`, [paper](https://arxiv.org/abs/2511.02230), [code](https://github.com/Hanchenli/vllm-continuum)) | ✅ running |
| CPU offloading | planned |
| Cost-based keep / offload / recompute controller | planned |

**Hardware:** current results are from one NVIDIA RTX 5080 (16 GB). The same harness is planned to run on
TPU later (vLLM with the tpu-inference backend). Prompts are pre-tokenized and tool gaps are deterministic,
so both platforms replay byte-identical workloads.

## How it works

```
LMCache agent traces ──► prepare_traces.py ──► replay.py ──► vLLM server ──► summary.json
 (767 sessions)          (pre-tokenize)        N concurrent    [LRU | Continuum]  hit rate vs. never-evict
TraceLab tool latencies ─► build_gap_model.py ─┘ sessions,                         oracle, JCT, TTFT,
                           (gaps per tool kind)   real gaps                        preemptions
```

- **Replay:** each session's turns are sent in order, waiting the tool gap between turns, with the original
  output length (`ignore_eos`).
- **Continuum fields:** every request carries `job_id`, `is_last_step` and `this_func_call` (the tool the
  original agent called next).
- **Tool gaps:** either the trace's own recorded gaps, or real-world latencies sampled per tool kind
  (shell, read, edit, web…) from TraceLab.
- **Cache metrics:** cache hits are compared with an oracle that never evicts, which gives reuse
  efficiency and prefill amplification.

## Repository layout

| Path | |
|---|---|
| `SETUP.md` | install, run, what every run records, gotchas |
| `RESULTS.md` | results log: one entry per experiment with commit, hardware, workload, command |
| `docs/DATA.md` | provenance: hardware, software versions, model snapshot, dataset revisions, checksums, licenses |
| `docs/CONTINUUM.md` | how the public Continuum code behaves (vs. the paper) and what our patch changes |
| `scripts/` | `serve.sh` (server start/stop + `server_info.json`), `prepare_traces.py`, `build_gap_model.py`, `replay.py`, `sweep.sh`, `compare.py`, `smoke_test.py` |
| `patches/` | the one change applied to the Continuum fork |
| `data/gap_models/` | TraceLab-derived tool-latency model (committed, 51 KB) |
| `runs/` | per-run `server_info.json` and `replay/summary.json` (raw per-request logs and Continuum timelines stay local, git-ignored) |

## Quick start

See `SETUP.md` for the full install. Once it's installed:

```bash
scripts/sweep.sh my_sweep "2 4 6" --num-sessions 16 --max-context 16384 \
    --gap-model data/gap_models/tracelab_claude_v0.0.1.json      # LRU vs Continuum, fresh server per run
python -I scripts/compare.py runs/my_sweep
```

## Data

LMCache Agentic Traces (CC BY 4.0) and TraceLab v0.0.1 (CC BY 4.0). See `docs/DATA.md` for revisions,
checksums and caveats.
