#!/usr/bin/env bash
# SSH into a TPU VM by name; the zone is looked up across PROFILES.
# Extra args go to gcloud, e.g. ssh.sh nb3258-v5e --command='ls /data'
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

name="${1:?usage: ssh.sh <vm-name> [gcloud tpu-vm ssh flags]}"
shift

zones=()
for p in "${PROFILES[@]}"; do
  profile "$p"
  zones+=("$ZONE")
  vms=$(gcloud alpha compute tpus tpu-vm list --zone="$ZONE" --format='value(name.basename())')
  if grep -qx "$name" <<<"$vms"; then
    exec gcloud alpha compute tpus tpu-vm ssh "$name" --zone="$ZONE" --tunnel-through-iap "$@"
  fi
done

echo "no TPU VM named '$name' in ${zones[*]}; infra/status.sh lists what exists" >&2
exit 1
