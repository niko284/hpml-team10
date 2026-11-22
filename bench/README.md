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

**Hardware:** the pilot in `RESULTS.md` ran on one NVIDIA RTX 5080 (16 GB) with the original
vllm-continuum fork (vLLM v0.10.2). From now on every run uses Google Cloud GPU and TPU VMs with the team's
vLLM fork (see the repository README). Prompts are pre-tokenized and tool gaps are deterministic, so both
platforms replay byte-identical workloads.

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

## Layout

| Path | |
|---|---|
| `prepare_traces.sh` | on a VM: build the pre-tokenized trace in `/data/traces` (pinned dataset revision, checksums) |
| `sweep.sh` | on a VM: policy x concurrency sweep, fresh `serve --dev` server per run, then `compare.py` |
| `profile.sh` | on a VM: recompute cost of the KV cache (cold and warm prefill time vs. tokens) on an idle server, `scripts/profile_prefill.py` |
| `scripts/` | `prepare_traces.py`, `build_gap_model.py`, `replay.py`, `compare.py`, `smoke_test.py`, `profile_prefill.py` |
| `RESULTS.md` | results log: one entry per experiment with commit, hardware, workload, command |
| `docs/DATA.md` | provenance: hardware, software versions, model snapshot, dataset revisions, checksums, licenses |
| `docs/CONTINUUM.md` | how the public Continuum code behaves (vs. the paper) |
| `data/gap_models/` | TraceLab-derived tool-latency model (committed, 51 KB) |
| `runs/` | RTX 5080 pilot summaries; new runs live in `gs://hpml-team10/results/runs/` |

How to run it: the repository README (`../README.md`).

## Data

LMCache Agentic Traces (CC BY 4.0) and TraceLab v0.0.1 (CC BY 4.0). See `docs/DATA.md` for revisions,
checksums and caveats.
