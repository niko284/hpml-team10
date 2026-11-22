#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

for p in "${PROFILES[@]}"; do
  profile "$p"
  [[ $DEVICE == tpu ]] || continue
  echo "== $p ($ZONE): TPU VMs (billing)"
  gcloud alpha compute tpus tpu-vm list --zone="$ZONE" \
    --format='table(name.basename(), acceleratorType, state, createTime)'
  echo "== $p ($ZONE): queued resources (hold quota in every state)"
  gcloud alpha compute tpus queued-resources list --zone="$ZONE" \
    --format='table(name.basename(), state.state, createTime)'
done

echo "== Compute Engine instances (all zones)"
gcloud compute instances list --format='table(name, zone.basename(), machineType.basename(), status)'
