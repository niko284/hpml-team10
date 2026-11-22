#!/usr/bin/env bash
# Ship the current commits (this repo's HEAD, the vLLM fork's VLLM_REF) to a running VM and install
# them there, including this repo's versions of the VM commands (serve, save, fetch-src). A GPU VM
# builds team10/vllm-gpu for the fork if it doesn't have it yet. Restart `serve` afterwards.
set -euo pipefail
cd "$(dirname "$0")"
source common.sh
not_on_vm

name="${1:?usage: sync.sh <vm-name>}"
find_vm "$name" || { echo "no VM named '$name'; infra/status.sh lists what exists" >&2; exit 1; }
src=$(ship_all) || { echo "could not ship the code to GCS; nothing was created" >&2; exit 1; }
repo=${src%% *}   # hpml-team10=gs://...
vm_ssh "$name" --command="set -e
sudo fetch-src $repo
for c in serve:serve.sh save:save.sh fetch-src:fetch_src.sh; do
  sudo install -m 755 /data/src/hpml-team10/infra/\${c#*:} /usr/local/bin/\${c%%:*}
done
sudo fetch-src $src"
