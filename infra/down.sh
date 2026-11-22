#!/usr/bin/env bash
# Delete all of your VMs: TPU queued resources and GPU instances named <owner>-*.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

me=$(owner)
for p in "${PROFILES[@]}"; do
  profile "$p"
  if [[ $DEVICE == tpu ]]; then
    for qr in $(gcloud alpha compute tpus queued-resources list --zone="$ZONE" --format='value(name.basename())'); do
      [[ $qr == "$me"-* ]] || continue
      echo "deleting $qr ($ZONE)"
      gcloud alpha compute tpus queued-resources delete "$qr" --zone="$ZONE" --force --quiet
    done
  else
    for z in "${ZONES[@]}"; do
      for vm in $(gcloud compute instances list --zones="$z" --format='value(name)'); do
        [[ $vm == "$me"-* ]] || continue
        echo "deleting $vm ($z)"
        gcloud compute instances delete "$vm" --zone="$z" --quiet
      done
    done
  fi
done
