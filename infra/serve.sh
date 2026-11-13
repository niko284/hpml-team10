#!/usr/bin/env bash
# Runs on the TPU VM, installed as `serve` by vm_setup.sh.
# usage: serve <model dir in /data/hf> [vllm serve args], e.g. serve Qwen3-4B --max-model-len 8192
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

model="${1:?usage: serve <model dir in /data/hf> [vllm serve args]}"
shift
[[ -f /data/ready ]] || { echo "VM setup still running (/data/ready missing)" >&2; exit 1; }

docker rm -f vllm &>/dev/null || true
docker run -d --name vllm --privileged --net host --shm-size=16G -v /data:/data \
  -e VLLM_XLA_CACHE_PATH=/data/xla-cache "$IMAGE" vllm serve "/data/hf/$model" "$@"

echo "vllm runs in the background: Ctrl-C only stops this log. Stop the server with: sudo docker rm -f vllm"
exec docker logs -f vllm
