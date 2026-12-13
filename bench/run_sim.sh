#!/usr/bin/env bash
# Run on Linux with the unified CPU vLLM checkout on PYTHONPATH.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:?profile}
traces=${2:?directory containing sessions.jsonl.gz and codex.jsonl.gz}
calibration=${3:?fresh calibrated profiles}
output=${4:?output root}
model=${5:?model configuration directory or HF model ID}
workers=${WORKERS:-4}
[[ $workers =~ ^[1-9][0-9]*$ ]]
if [[ $profile == tpu_v5e || $profile == l4 ]]; then
  test -s "$calibration/sources.json"
  test -s "$calibration/validation.json"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$output"
pids=()
for ((i=0; i<workers; i++)); do
  python -u bench/scripts/sim/campaign.py "$profile" --traces "$traces" \
    --calibration "$calibration" --output "$output" --model "$model" \
    --worker "$i" --shards "$workers" --execute --resume \
    >> "$output/$profile-worker-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
