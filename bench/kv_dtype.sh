#!/usr/bin/env bash
# Three matched GPU configurations, each with separate speed and quality servers.
set -euo pipefail
source /etc/team10.env
[[ $DEVICE == gpu ]]
name=${1:?fresh name}
[[ $name =~ ^[a-zA-Z0-9_-]+$ && ! -e /data/results/runs/$name ]]
trap 'serve stop' EXIT
for config in fa_bf16 triton_bf16 triton_fp8; do
  backend=TRITON_ATTN
  dtype=auto
  [[ $config != fa_bf16 ]] || backend=FLASH_ATTN
  [[ $config != triton_fp8 ]] || dtype=fp8
  for phase in speed quality; do
    flags=(--max-model-len 32768 --gpu-memory-utilization 0.90)
    if [[ $phase == quality ]]; then
      flags=(--max-model-len 29696 --gpu-memory-utilization 0.86 --max-num-batched-tokens 512)
    fi
    run="$name/$config/$phase"
    out="/data/results/runs/$name/$config"
    serve --dev --bg --run "$run" Qwen3-4B --attention-backend "$backend" \
      --block-size 32 --kv-cache-dtype "$dtype" "${flags[@]}"
    python3 bench/scripts/check_tokens.py "$out/$phase/tokens.json"
    docker exec -w /data/src/hpml-team10/bench vllm python3 scripts/kv_dtype_check.py \
      --phase "$phase" --out "$out/$phase.json"
    serve stop
    gcloud storage rsync --recursive "$out" "${TEAM10_BUCKET:-gs://hpml-team10}/results/runs/$name/$config"
  done
done
