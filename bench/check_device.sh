#!/usr/bin/env bash
set -euo pipefail
source /etc/team10.env
name="${1:?unique campaign name}_$ACCELERATOR"
root="/data/results/runs/$name"
[[ ! -e $root ]] || exit 1
trap 'serve stop' EXIT
for mode in baseline always_hold cost_release; do
  args=()
  reference=()
  if [[ $mode != baseline ]]; then
    # Fixture only. Calibrate throughput separately before any timed campaign.
    args=(--scheduling-policy continuum --additional-config "{\"continuum\":{\"ttl\":\"$mode\",\"prefill_tps\":5000}}")
    reference=("$root/baseline/tokens.json")
  fi
  serve --dev --bg --run "$name/$mode" Qwen3-4B --max-model-len 16384 --block-size 32 \
    --num-gpu-blocks-override 1591 "${args[@]}"
  python3 bench/scripts/check_tokens.py "$root/$mode/tokens.json" "${reference[@]}"
  serve stop
  gcloud storage rsync --recursive "$root" "${TEAM10_BUCKET:-gs://hpml-team10}/results/runs/$name"
done
echo "Device probes passed on $ACCELERATOR"
