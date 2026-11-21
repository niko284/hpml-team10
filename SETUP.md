# Local GPU setup (Step 0)

Tested 2026-11-15 on RTX 5080 16 GB (sm_120), driver 595.99 / CUDA 13.2, no nvcc.

## What the Continuum fork is

`vllm-continuum/` = github.com/Hanchenli/vllm-continuum @ `316a587`.
It is **vLLM v0.10.2 + Python-only changes** (verified by tree diff: `csrc/`, `cmake/`,
`CMakeLists.txt`, `requirements/` are byte-identical to the v0.10.2 tag). So we install
it editable on top of the official v0.10.2 wheel's compiled kernels — no CUDA build.
The wheel ships sm_70…sm_120 (Blackwell OK), torch 2.8.0+cu128.

Continuum code lives in:
- `vllm/v1/core/estimate_with_func.py` — `ToolCallEstimator`, `ToolCallParser`, `Continuum_Recorder`
- `vllm/v1/core/sched/scheduler.py` — pin on finish (`_free_blocks`), unpin on TTL / next turn
- `vllm/v1/core/sched/request_queue.py`, `vllm/config/scheduler.py` — `--scheduling-policy continuum`
- request fields `job_id`, `is_last_step` (top-level in the chat/completions JSON body)

## Install

```bash
uv venv --python 3.12 .venv
cd vllm-continuum && source ../.venv/bin/activate
# wheel: https://pypi.org/project/vllm/0.10.2/  (vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl)
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION=/path/to/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl \
  uv pip install -e . --exclude-newer 2025-09-20
```

`--exclude-newer` matters: without it uv pulls transformers 5.x etc., which v0.10.2 predates.

## Run

```bash
scripts/serve.sh start <run_name>                                # baseline: vLLM LRU + prefix caching
scripts/serve.sh start <run_name> --scheduling-policy continuum  # Continuum
python scripts/smoke_test.py --job-id j0 --tool-seconds 1
scripts/serve.sh stop     # graceful; writes runs/<run_name>/scheduler_timestamps
```

Qwen3-4B bf16 at `--max-model-len 16384 --gpu-memory-utilization 0.90`: weights 7.56 GiB,
KV cache 4.93 GiB = **35,888 tokens** (~2 concurrent 16k contexts) — good for creating memory pressure.

## Trace replay (Step 1)

```bash
git -C vllm-continuum apply ../patches/continuum-client-func-call.patch   # client-supplied tool names
hf download sammshen/lmcache-agentic-traces --repo-type dataset --local-dir data/lmcache-agentic-traces
python -I scripts/prepare_traces.py --data-dir data/lmcache-agentic-traces/data \
    --tokenizer Qwen/Qwen3-4B --out data/processed/qwen3/sessions.jsonl.gz      # ~2 min, 767 sessions
scripts/sweep.sh <name> "2 4 6" --num-sessions 16 --max-context 16384      # baseline vs continuum
python -I scripts/compare.py runs/<name>
```
`replay.py` sends pre-tokenized prompts to `/v1/completions` (identical bytes on GPU and TPU) and reports
cache hit rate against a never-evicting oracle (`--block-size` must match the server). Results go in `RESULTS.md`.

## Gotchas

- **First request after startup takes ~30 s** (lazy kernel JIT). Benchmarks need a warmup request.
- `HF_HUB_OFFLINE=1` is set by serve.sh. The local HF OAuth token is expired; re-run
  `hf auth login` before downloading gated models (Llama-3.1-8B).
- Don't `pkill -f "vllm serve"` from a shell whose own command line contains that string; use `serve.sh stop`.
- `--generation-config vllm` stops the model's HF generation config from overriding sampling params.

## Continuum preview code vs. the paper (important for Step 1+)

- **TTL is a fixed 2 s** (`FIXED_THRESHOLD_CONTINUUM`): pin for 2 s if the tool's running-average
  latency is ≤ 2 s or unknown, otherwise don't pin. No turn-count / CDF-based TTL as described in the paper.
- **Pinning only happens if the output contains exactly one ` ```bash ` block** (mini-swe-agent format),
  parsed from the detokenized output. A trace replay with `ignore_eos` random tokens, or OpenHands-style
  tool calls, will **never pin** → Continuum silently degenerates to baseline. The replayer must either emit
  the bash block or we add a parser path that takes the tool name from the request (`this_func_call` is
  already a request field but gets overwritten by the parser).
- TTL expiry is checked only at the start of a scheduler step, so on an idle engine a pin outlives its TTL
  until the next request arrives (harmless without load; under load steps run continuously).
- Without memory pressure baseline and Continuum behave identically (both got 98.5% prefix hit on turn 2,
  even with a 3 s tool > TTL) — differences only appear once LRU has to evict.
