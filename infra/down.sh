#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

me=$(owner)
for p in "${PROFILES[@]}"; do
  profile "$p"
  for qr in $(gcloud alpha compute tpus queued-resources list --zone="$ZONE" --format='value(name.basename())'); do
    [[ $qr == "$me"-* ]] || continue
    echo "deleting $qr ($ZONE)"
    gcloud alpha compute tpus queued-resources delete "$qr" --zone="$ZONE" --force --quiet
  done
done
