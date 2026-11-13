#!/usr/bin/env bash
# Runs on the TPU VM, installed as `serve` by vm_setup.sh.
# usage: serve [--dev] <model dir in /data/hf> [vllm serve args], e.g. serve Qwen3-4B --max-model-len 8192
#   --dev  run the forks in /data/src instead of the vLLM / tpu-inference inside the image
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

mounts=()
if [[ ${1:-} == --dev ]]; then
  shift
  # The image has editable installs at these paths, so mounting over them swaps in the fork's code.
  for pkg in vllm tpu_inference; do
    [[ -d /data/src/$pkg ]] && mounts+=(-v "/data/src/$pkg:/workspace/$pkg")
  done
  (( ${#mounts[@]} )) || { echo "--dev: no forks in /data/src (set VLLM_FORK / TPU_INFERENCE_FORK in infra/common.sh)" >&2; exit 1; }
fi

model="${1:?usage: serve [--dev] <model dir in /data/hf> [vllm serve args]}"
shift
[[ -f /data/ready ]] || { echo "VM setup still running (/data/ready missing)" >&2; exit 1; }

docker rm -f vllm &>/dev/null || true
docker run -d --name vllm --privileged --net host --shm-size=16G -v /data:/data "${mounts[@]}" \
  -e VLLM_XLA_CACHE_PATH=/data/xla-cache "$IMAGE" vllm serve "/data/hf/$model" "$@"

echo "vllm runs in the background: Ctrl-C only stops this log. Stop the server with: sudo docker rm -f vllm"
exec docker logs -f vllm
