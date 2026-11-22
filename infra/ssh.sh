#!/usr/bin/env bash
# SSH into a TPU or GPU VM by name; the zone is looked up across PROFILES.
# Extra args go to gcloud, e.g. ssh.sh nb3258-v5e --command='ls /data'
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

name="${1:?usage: ssh.sh <vm-name> [gcloud ssh flags]}"
shift
find_vm "$name" || { echo "no VM named '$name'; infra/status.sh lists what exists" >&2; exit 1; }
vm_ssh "$name" "$@"
