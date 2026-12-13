#!/usr/bin/env bash
# Validate a fresh L4 worker before timing a workload on this build.
set -euo pipefail
source /etc/team10.env
[[ $ACCELERATOR == nvidia-l4 ]]
name=${1:?fresh campaign name required}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}
[[ $VLLM_BATCH_INVARIANT == 0 || $VLLM_BATCH_INVARIANT == 1 ]]
probe="${name}probe"
bash bench/check_gpu_repeat.sh "$probe"
folder="/data/results/runs/${probe}_$ACCELERATOR"
python3 bench/scripts/verify_probes.py "$folder" repeat always_hold cost_release > "$folder/checks.json"
gcloud storage cp "$folder/checks.json" "${TEAM10_BUCKET:-gs://hpml-team10}/results/runs/${probe}_$ACCELERATOR/checks.json"
