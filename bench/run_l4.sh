#!/usr/bin/env bash
# Run only on an L4 VM with a fresh campaign name. Retain failed checks in GCS.
set -euo pipefail
source /etc/team10.env
[[ $ACCELERATOR == nvidia-l4 ]]
name=${1:?fresh campaign name required}
shift
selection=()
if (( $# )); then
  for id in "$@"; do [[ $id =~ ^[0-9a-f]{16}$ ]] || exit 1; done
  selection=(--only "$@")
fi
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}
[[ $VLLM_BATCH_INVARIANT == 0 || $VLLM_BATCH_INVARIANT == 1 ]]
probe="${name}probe"
bash bench/check_gpu_repeat.sh "$probe"
folder="/data/results/runs/${probe}_$ACCELERATOR"
python3 bench/scripts/verify_probes.py "$folder" repeat always_hold cost_release > "$folder/checks.json"
gcloud storage cp "$folder/checks.json" "${TEAM10_BUCKET:-gs://hpml-team10}/results/runs/${probe}_$ACCELERATOR/checks.json"
python3 -u bench/scripts/campaign.py l4 --suite l4_pilot l4_pilot_load l4_cost_trace \
  l4_cost_tracelab l4_final_r1_B l4_final_r2_B "${selection[@]}" --execute "$name"
