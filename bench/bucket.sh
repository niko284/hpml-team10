#!/usr/bin/env bash
# Run on a STEP_LOG_BUILD=1 v5e VM. Use a new prefix for each attempt.
set -euo pipefail
source /etc/team10.env
[[ $ACCELERATOR == v5litepod-1 ]]
name=${1:?unique run name}
seed=${2:?trial seed}
[[ $name =~ ^[a-zA-Z0-9_-]+$ && $seed =~ ^[01]$ ]]
out=/data/results/runs/$name
[[ ! -e $out ]]
trap 'serve stop' EXIT
# 256 request slots cover the 129/130 decode trials. A bigger block keeps the
# 32k context page table within TPU shared memory. This is a separate geometry.
serve --dev --bg --steps --run "$name" Qwen3-4B --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --kv-cache-dtype auto --block-size 64 \
  --max-num-batched-tokens 2048 --max-num-seqs 256
python3 bench/scripts/check_tokens.py "$out/tokens.json"
client=(docker exec -w /data/src/hpml-team10/bench vllm python3 -u scripts/tpu_bucket_bench.py
  --run "$out" --seed "$seed" --block-size 64 --max-num-seqs 256)
"${client[@]}" --dry-run
"${client[@]}"
serve stop
test -s "$out/engine_steps.jsonl"
if grep -qE 'Traceback|recompilation error' "$out/server.log"; then
  echo "Check the server log before using these data" >&2
  exit 1
fi
python3 bench/scripts/tpu_bucket_bench.py --run "$out" --analyze --block-size 64 --max-num-seqs 256
