#!/usr/bin/env bash
# Startup script: runs as root on every boot of the TPU VM.
set -euo pipefail
export HOME=/root  # startup scripts run without HOME; root's docker config must land in /root/.docker

rm -f /data/ready
gcloud auth configure-docker us-west4-docker.pkg.dev --quiet
mkdir -p /data/hf
gcloud storage rsync --recursive gs://hpml-team10/hf /data/hf
touch /data/ready
