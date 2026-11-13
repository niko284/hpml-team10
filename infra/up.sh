#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

profile "${1:?usage: up.sh <v5e|v6e> [max-run-duration, default 4h]}"
name="$(owner)-$1"

metadata="team10-image=$IMAGE,team10-accelerator=$ACCELERATOR,team10-fork-branch=$FORK_BRANCH"
[[ -z $VLLM_FORK ]] || metadata+=",team10-vllm-fork=$VLLM_FORK"
[[ -z $TPU_INFERENCE_FORK ]] || metadata+=",team10-tpu-inference-fork=$TPU_INFERENCE_FORK"

gcloud alpha compute tpus queued-resources create "$name" \
  --node-id="$name" \
  --zone="$ZONE" \
  --accelerator-type="$ACCELERATOR" \
  --runtime-version="$RUNTIME" \
  --provisioning-model=flex-start \
  --max-run-duration="${2:-4h}" \
  --internal-ips \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --metadata="$metadata" \
  --metadata-from-file=startup-script=vm_setup.sh,team10-serve=serve.sh,team10-save=save.sh

while true; do
  state=$(gcloud alpha compute tpus queued-resources describe "$name" --zone="$ZONE" --format='value(state.state)')
  case $state in
    ACTIVE) break ;;
    FAILED|SUSPENDING|SUSPENDED) echo "$name: $state; it still holds quota, run infra/down.sh" >&2; exit 1 ;;
  esac
  echo "$name: $state"
  sleep 30
done

echo "$name is up. Setup is finished once /data/ready exists on the VM."
echo "connect: infra/ssh.sh $name    then on the VM: serve Qwen3-4B --max-model-len 8192"
