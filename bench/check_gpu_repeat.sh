#!/usr/bin/env bash
# Compare two independent cold baseline processes before comparing a scheduler change.
set -euo pipefail
source /etc/team10.env
[[ $DEVICE == gpu ]]
name="${1:?unique name}_$ACCELERATOR"
root="/data/results/runs/$name"
[[ ! -e $root ]]
trap 'serve stop' EXIT
for mode in baseline repeat always_hold cost_release; do
  args=()
  case $mode in
    always_hold|cost_release)
      args=(--scheduling-policy continuum --additional-config "{\"continuum\":{\"ttl\":\"$mode\",\"prefill_tps\":5000}}") ;;
  esac
  serve --dev --bg --run "$name/$mode" Qwen3-4B --max-model-len 16384 --block-size 32 \
    --num-gpu-blocks-override 1591 "${args[@]}"
  python3 bench/scripts/check_tokens.py "$root/$mode/tokens.json"
  serve stop
  gcloud storage rsync --recursive "$root/$mode" "${TEAM10_BUCKET:-gs://hpml-team10}/results/runs/$name/$mode"
done
for mode in repeat always_hold cost_release; do
  cmp "$root/baseline/tokens.json" "$root/$mode/tokens.json"
done
