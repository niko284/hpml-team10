# Setup (NVIDIA GPU)

Tested on an RTX 5080 16 GB (Blackwell, sm_120), driver 595.99, Ubuntu with Linux 7.0. No CUDA toolkit
(`nvcc`) is needed. Requirements: an NVIDIA driver recent enough for CUDA 12.8 wheels (≥ 570),
[uv](https://github.com/astral-sh/uv), ~25 GB of disk.
Exact versions and checksums of everything below are in `docs/DATA.md`.

## 1. Serving engine (Continuum fork on prebuilt vLLM v0.10.2 kernels)

The fork changes only Python files (`docs/CONTINUUM.md`), so it is installed in editable mode on top of the
official v0.10.2 wheel's compiled kernels. There's no CUDA build.

```bash
git clone https://github.com/Hanchenli/vllm-continuum && git -C vllm-continuum checkout 316a587
git -C vllm-continuum apply ../patches/continuum-client-func-call.patch

uv venv --python 3.12 .venv && source .venv/bin/activate
curl -L --fail -o /tmp/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl \
  https://files.pythonhosted.org/packages/a2/1a/365479f413e7408b314c0237d6c929569874d5c002bc7c8b5a7fbf40c7d9/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl
(cd vllm-continuum && VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION=/tmp/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl \
  uv pip install -e . --exclude-newer 2025-09-20)
uv pip install pyarrow pandas aiohttp --exclude-newer 2025-09-20
```

`--exclude-newer 2025-09-20` resolves dependencies as of the v0.10.2 release. Without it, uv installs
transformers 5.x and other packages that v0.10.2 predates.

## 2. Model and data

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
hf download sammshen/lmcache-agentic-traces --repo-type dataset \
  --revision 6e043b9e89865df3aec19fd5679286b683bfd70e --local-dir data/lmcache-agentic-traces
python -I scripts/prepare_traces.py --data-dir data/lmcache-agentic-traces/data \
  --tokenizer Qwen/Qwen3-4B --out data/processed/qwen3/sessions.jsonl.gz      # ~2 min, 767 sessions
```

Check that the pre-tokenized trace is identical to everyone else's (expect `facf97c7…`):
```bash
zcat data/processed/qwen3/sessions.jsonl.gz | sha256sum
```

The TraceLab gap model is committed (`data/gap_models/`). You only need the source trace to rebuild it:
```bash
curl -L --fail -o data/tracelab/syfi_coding_trace.jsonl.gz --create-dirs \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
python -I scripts/build_gap_model.py --trace data/tracelab/syfi_coding_trace.jsonl.gz \
  --out data/gap_models/tracelab_claude_v0.0.1.json
```

## 3. Run

Smoke test (one 2-turn agent; checks the server, prefix caching and Continuum's pin/unpin):
```bash
scripts/serve.sh start smoke --scheduling-policy continuum
python scripts/smoke_test.py --job-id j0 --tool-seconds 1
scripts/serve.sh stop          # graceful stop: writes runs/smoke/scheduler_timestamps
```

Benchmark sweep (LRU vs. Continuum, fresh server per run so neither the prefix cache nor Continuum's learned
tool latencies carry over):
```bash
scripts/sweep.sh <name> "2 4 6" --num-sessions 16 --max-context 16384                 # recorded gaps
scripts/sweep.sh <name> "2 4 6" --gap-model data/gap_models/tracelab_claude_v0.0.1.json --gap-seed 0
python -I scripts/compare.py runs/<name>
```

- `serve.sh` settings: `MAX_LEN` (default 16384) and `GPU_UTIL` (default 0.90).
- `replay.py --help` lists the workload options: `--source swebench|gaia|wildclaw|all`, `--num-sessions`,
  `--seed`, `--max-context`, `--concurrency` / `--session-rate`, `--gap-model`, `--gap-cap`, `--time-scale`.

With Qwen3-4B at `MAX_LEN=16384 GPU_UTIL=0.90` on the RTX 5080: weights 7.56 GiB, KV cache 4.93 GiB ≈ 35.9k
tokens (about two 16k contexts). That's small enough to create memory pressure with a few concurrent agents.

## What every run records

| File | Written by | In git | Contents |
|---|---|---|---|
| `runs/<run>/server_info.json` | `serve.sh` | yes | host, GPU, driver, CUDA/torch/vllm, fork commit + patch sha256, model snapshot, serve args, measured KV-cache size |
| `runs/<run>/replay/summary.json` | `replay.py` | yes | metrics, all replay args, manifest (trace content sha256, gap model sha256 + source, project git commit + dirty flag) |
| `runs/<run>/replay/{requests,sessions}.jsonl` | `replay.py` | no (local) | per request / per session raw data (incl. recorded vs. resampled gap) |
| `runs/<run>/scheduler_timestamps` | Continuum, on graceful `serve.sh stop` | no (local) | per-job arrival / pin / unpin / eviction timeline |

Raw logs grow quickly with sweep size (tens of MB per sweep), so only the summaries are committed.

Commit before a sweep so `project_git_commit` identifies the exact code; `project_git_dirty` flags
uncommitted changes (outputs under `runs/` don't count). Server logs go to `logs/` (git-ignored).

## Gotchas

- **The first request after startup takes ~30 s** (lazy kernel compilation). `replay.py` sends a warmup
  request and then resets the prefix cache. That reset needs `VLLM_SERVER_DEV_MODE=1`, which `serve.sh` sets.
- **`serve.sh` sets `HF_HUB_OFFLINE=1`,** so download models before starting the server. Gated models
  (e.g. Llama-3.1-8B) also need `hf auth login`.
- **Stop the server with `serve.sh stop`,** not `pkill -f "vllm serve"`: that pattern also matches the shell
  running the command. A graceful stop is also what writes Continuum's `scheduler_timestamps`.
- **`--generation-config vllm`** (set by `serve.sh`) stops the model's Hugging Face generation config from
  overriding sampling parameters.
