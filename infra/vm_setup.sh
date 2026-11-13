#!/usr/bin/env bash
# Startup script: runs as root on every boot of the TPU VM.
# up.sh passes team10-* metadata: image, accelerator, fork-branch, serve and save,
# plus vllm-fork and tpu-inference-fork once those are set in common.sh.
set -euo pipefail
export HOME=/root  # startup scripts run without HOME; root's docker config must land in /root/.docker

md() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
IMAGE=$(md team10-image)
ACCELERATOR=$(md team10-accelerator)
# Compiled programs only run on the chip and image that produced them.
CACHE=gs://hpml-team10/xla-cache/$ACCELERATOR/${IMAGE##*:}

rm -f /data/ready
mkdir -p /data/hf /data/xla-cache
printf 'IMAGE=%s\nCACHE=%s\n' "$IMAGE" "$CACHE" > /etc/team10.env
for cmd in serve save; do
  md "team10-$cmd" > "/usr/local/bin/$cmd"
  chmod +x "/usr/local/bin/$cmd"
done

gcloud auth configure-docker us-west4-docker.pkg.dev --quiet

# Pull the image while the weights and cache sync; all three are network-bound.
docker pull --quiet "$IMAGE" &
pull=$!

# rsync errors on a missing source prefix: hf/ until weights are staged,
# and the cache until this accelerator + image has been saved once.
sync_down() {
  if gcloud storage ls "$1/" &>/dev/null; then
    gcloud storage rsync --recursive "$1" "$2"
  fi
}
sync_down gs://hpml-team10/hf /data/hf
sync_down "$CACHE" /data/xla-cache

# Forks for `serve --dev`. Root clones them; any user may edit and `git pull`.
clone_fork() {  # $1 = metadata key, $2 = target dir
  local url
  url=$(md "$1" || true)
  [[ -n $url ]] || return 0
  git clone --quiet --filter=blob:none --branch "$(md team10-fork-branch)" "$url" "$2"
  chmod -R a+rwX "$2"
}
git config --system --add safe.directory '*'
clone_fork team10-vllm-fork /data/src/vllm
clone_fork team10-tpu-inference-fork /data/src/tpu_inference

wait "$pull"
touch /data/ready
