#!/usr/bin/env bash
# Runs on the TPU VM, installed as `save` by vm_setup.sh.
# Uploads new compile-cache entries and /data/results to GCS; never deletes anything remote.
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

gcloud storage rsync --recursive /data/xla-cache "$CACHE"
if [[ -d /data/results ]]; then
  gcloud storage rsync --recursive /data/results gs://hpml-team10/results
fi
