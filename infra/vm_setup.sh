#!/usr/bin/env bash
# Startup script: runs as root on every boot of the TPU VM.
set -euo pipefail
export HOME=/root  # startup scripts run without HOME; root's docker config must land in /root/.docker

IMAGE=vllm/vllm-tpu:v0.33.0

rm -f /data/ready
gcloud auth configure-docker us-west4-docker.pkg.dev --quiet

# Pull the image while the weights sync; both are network-bound.
docker pull --quiet "$IMAGE" &
pull=$!

mkdir -p /data/hf
# rsync errors on a missing source prefix, and hf/ stays empty until weights are staged.
if gcloud storage ls gs://hpml-team10/hf/ &>/dev/null; then
  gcloud storage rsync --recursive gs://hpml-team10/hf /data/hf
fi

wait "$pull"
touch /data/ready
