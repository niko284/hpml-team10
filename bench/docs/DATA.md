# Data, models and hardware: provenance

Everything a run depends on, pinned. Large files are git-ignored. Each one is
listed here with the exact revision and checksum needed to fetch it again and
confirm it's identical.

## Hardware (all GPU runs so far)

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, 16 GB (16,303 MiB), compute capability 12.0 (Blackwell) |
| Driver / CUDA | 595.99.02 / CUDA 13.2 driver API; torch 2.8.0+cu128 |
| CPU / RAM | AMD Ryzen 7 9800X3D (8 cores, 16 threads) / 30.5 GB |
| OS | Ubuntu, Linux 7.0.0-43-generic |

Each server run also writes `runs/<run>/server_info.json` (see `scripts/server_info.py`).
Runs before commit `60c2f2a` (`runs/pilot`, `runs/test_continuum`) predate that file and used the
hardware above. TPU runs are planned later with the same pre-tokenized trace and gap model; their
hardware will be recorded the same way.

## Serving stack

RTX 5080 pilot only. Cloud VM runs use the team's vLLM fork (upstream `7b77ed5` + Continuum port) on
`vllm/vllm-tpu:v0.33.0` / `vllm/vllm-openai:v0.33.0`; each run's `run_info.json` records the exact
image digest and commits.

| | Version | Notes |
|---|---|---|
| vllm-continuum | github.com/Hanchenli/vllm-continuum @ `316a58794a6ff86b216e579b74fd56ed0c5a911f` | = vLLM v0.10.2 + Continuum (Python-only; `csrc/` identical to v0.10.2) |
| Our patch | `patches/continuum-client-func-call.patch` (diff sha256 `0a8d2a8b…`) | client-supplied `this_func_call` takes precedence over output parsing |
| Kernels | PyPI `vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl` | via `VLLM_USE_PRECOMPILED=1` |
| Python deps | resolved with `uv … --exclude-newer 2025-09-20` | transformers 4.56.2, torch 2.8.0 |

## Model

| | |
|---|---|
| Model | `Qwen/Qwen3-4B`, HF snapshot `1cfa9a7208912126459214e8b04321603b3df60c`, bf16 |
| On RTX 5080 @ `--gpu-memory-utilization 0.90`, `--max-model-len 16384` | weights 7.56 GiB, KV cache 4.93 GiB ≈ 35.9k tokens (block size 16; varies by ~16 tokens between boots) |

## Workload 1: LMCache Agentic Traces (conversations, output lengths, recorded gaps)

| | |
|---|---|
| Source | HF dataset `sammshen/lmcache-agentic-traces` (canonical; `DiscoPosse/…` is a byte-identical mirror) |
| Revision | `6e043b9e89865df3aec19fd5679286b683bfd70e` |
| License | CC BY 4.0 |
| Contents | 767 sessions / 24,880 turns: SWE-bench 665 (OpenHands CodeAct; MiniMax-M2.5, Claude Sonnet 4.6, DeepSeek V3.1), GAIA 94 (Claude Sonnet 4.6, Inspect AI), WildClaw 8 (Claude Opus 4.6). The dataset card says 787; the files contain 767. |
| Files (sha256) | 5 parquet shards; full checksums below |
| Pre-tokenized | `data/processed/qwen3/sessions.jsonl.gz` from `scripts/prepare_traces.py` (Qwen3-4B chat template, `enable_thinking=False`), **content sha256 `facf97c7bc718cb4551af537507cca2d128069df8fe24f8116998f6068caf516`** (hash of the decompressed bytes; gzip headers carry mtimes). Every replay's `summary.json` records this hash. |

Full parquet checksums:
```
7d8fde279e899c0cd97e1b4b73dd2a0d76132c533e77ac1cdd310494710d7447  train-00000-of-00005.parquet
594c934498c9d099e75f9d3332feaaed3587b8b0b8eeb5063e79514cc2aedc8f  train-00001-of-00005.parquet
476b661879f28732bf5c56af4887666194b4f489a1128af59e58bdbfdf6d1ccc  train-00002-of-00005.parquet
ca61176d73e4de62e273983a44531ceeacb251405f8db3b92a791d9343e2c66f  train-00003-of-00005.parquet
a59fe71cf84ae0beb460cabb4edfd3e04f7da945c5d6777ae5df18716eceab71  train-00004-of-00005.parquet
```

Characteristics under the Qwen3 tokenizer:

| Source | First-turn prompt p50 | Final prompt p50 / p90 | Token prefix reuse | Recorded gap p50 / p90 | Gaps > 2 s |
|---|---|---|---|---|---|
| SWE-bench | 9.8k | 33.6k / 48.1k | 96.1% | 0.70 / ~1.2 s | ~5% |
| GAIA | 0.4k | 20.5k / 39.8k | 83.8% | 2.18 / 6.57 s | 55% |
| WildClaw | 7.0k | 12.1k / 32.9k | 88.5% | 0.15 / 8.17 s | 19% |

How we use it:
- **Prompts are the original agent's conversation.** Our generated outputs are filler (`ignore_eos`,
  `max_tokens = output_length`), so they never prefix-match the next turn. The never-evicting
  oracle in `replay.py` accounts for that.
- **Tool names come from the original agent's next call.** They're extracted the way Continuum's own
  parser does it (bash commands by first word, e.g. `cd`) and sent to Continuum as `this_func_call`.
- **`--max-context` truncates each session** before its first turn with prompt + output over the cap
  (16k keeps ≈ 9–12 SWE-bench turns; 32k keeps ≈ 30).

## Workload 2: TraceLab tool latencies (realistic gaps)

| | |
|---|---|
| Source | github.com/uw-syfi/TraceLab, release **v0.0.1**, `syfi_coding_trace.jsonl.gz` |
| sha256 | `9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b` (matches the README) |
| License | CC BY 4.0. Paper: arXiv 2606.30560 |
| Contents | 357,161 LLM rounds, 432,510 tool records, 43 developers' real Claude Code / Codex sessions |
| Derived | `data/gap_models/tracelab_claude_v0.0.1.json` (committed), from `scripts/build_gap_model.py` |

Gap model (Claude rows only):

| Kind | TraceLab tools | n | p50 | p90 | p99 | > 2 s |
|---|---|---|---|---|---|---|
| shell | Bash | 66,850 | 0.41 s | 30.3 s | 443 s | 36% |
| read | Read | 32,249 | 0.04 s | 0.43 s | 6.6 s | 2% |
| edit | Edit | 18,282 | 0.10 s | 2.24 s | 76 s | 10% |
| write | Write | 3,827 | 0.10 s | 4.46 s | 129 s | 14% |
| search | Grep, Glob | 4,280 | 0.14 s | 0.60 s | 8.0 s | 3% |
| web | WebFetch | 2,352 | 5.80 s | 34.9 s | 246 s | 91% |
| web_search | WebSearch | 908 | 25.2 s | 154 s | 291 s | 100% |

Trace tool → kind (in `replay.py:tool_kind`):
- `str_replace_editor:view` → read; `:create` → write; other `str_replace_editor:*` → edit.
- `web_browser_*` and `fetch` → web.
- `think`, `task_tracker:*`, and no tool call → keep the recorded gap.
- Everything else (bash commands, `python`, `execute_ipython_cell`, WildClaw `exec:*`) → shell.

Caveats:
- **Claude Bash/Read/Edit/Write only have wall latency** (tool emitted → result). Where a developer
  approved commands by hand, that time is included. It's still a real pause from the serving
  engine's point of view, but it isn't pure execution time.
- **Codex rows are excluded.** Codex splits long commands into `exec_command` plus repeated
  `write_stdin` polls, which don't map onto one tool call.
- **Human-wait tools are excluded** (`AskUserQuestion`, `ExitPlanMode`, …).
- **The public release has no executable names**, so `pytest` and `ls` share the shell distribution.
- **Resampling is deterministic:** a function of `(--gap-seed, session_id, turn)`, so every policy and
  run sees identical gaps. `--gap-cap` bounds the tail; record it when used.

The "FreeInference Agentic Trace" in the original project plan could not be located (searched
2026-11-21), so TraceLab is used as the source of real-world tool latencies.
