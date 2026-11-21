#!/usr/bin/env bash
# Ship the current commits (this repo's HEAD, the vLLM fork's VLLM_REF) to a running VM and install
# them there; a GPU VM rebuilds its team10/vllm-gpu image if the fork changed. Restart `serve` after.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh

name="${1:?usage: sync.sh <vm-name>}"
find_vm "$name" || { echo "no VM named '$name'; infra/status.sh lists what exists" >&2; exit 1; }
src=$(ship_all)
vm_ssh "$name" --command="sudo fetch-src $src"
