#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

profile "${1:?usage: up.sh <v5e|v6e> [max-run-duration, default 4h]}"
name="$(owner)-$1"

gcloud alpha compute tpus queued-resources create "$name" \
  --node-id="$name" \
  --zone="$ZONE" \
  --accelerator-type="$ACCELERATOR" \
  --runtime-version="$RUNTIME" \
  --provisioning-model=flex-start \
  --max-run-duration="${2:-4h}" \
  --internal-ips \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --metadata-from-file=startup-script=vm_setup.sh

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
echo "gcloud alpha compute tpus tpu-vm ssh $name --zone=$ZONE --tunnel-through-iap"
