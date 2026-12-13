#!/usr/bin/env bash
# Runs on a VM (TPU or GPU). Profiles the recompute cost of the KV cache (Continuum's Prefill-Reload)
# on an otherwise idle team10 vLLM server with the same settings as the sweeps.
#   bench/profile.sh [profile_prefill.py args...]
# env: MODEL (default Qwen3-4B), SERVE_ARGS (default: the matched-cache settings used by the sweeps)
# Result: /data/results/runs/profile_<accelerator>/prefill_profile.json (+ run_info.json, server.log);
#         `save` uploads it.
set -uo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
source /etc/team10.env
MODEL="${MODEL:-Qwen3-4B}"
SERVE_ARGS="${SERVE_ARGS:---max-model-len 16384 --block-size 32 --num-gpu-blocks-override 1591}"
run="${PROFILE_RUN:-profile_${ACCELERATOR}}"
[[ ! -e /data/results/runs/$run ]] || exit 1

if sudo docker ps --format '{{.Names}}' | grep -qx vllm; then
  echo "a vllm server is running (a sweep?); profile needs an idle server -- stop it first" >&2
  exit 1
fi

# shellcheck disable=SC2086 # SERVE_ARGS is a word list
serve --dev --bg --run "$run" "$MODEL" $SERVE_ARGS || exit 1
sudo docker exec -w "$bench" vllm python3 scripts/profile_prefill.py \
  --out "/data/results/runs/$run/prefill_profile.json" "$@"
status=$?
serve stop
exit $status
