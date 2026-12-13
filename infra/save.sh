#!/usr/bin/env bash
# Runs on the VM, installed as `save` by vm_setup.sh.
# Uploads new compile-cache entries (TPU), traces and /data/results to GCS; never deletes anything remote.
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

[[ -z $CACHE ]] || gcloud storage rsync --recursive /data/xla-cache "$CACHE"
for d in traces results; do
  if [[ -d /data/$d ]] && [[ -n $(ls -A "/data/$d") ]]; then
    gcloud storage rsync --recursive "/data/$d" "${TEAM10_BUCKET:-gs://hpml-team10}/$d"
  fi
done
