#!/usr/bin/env bash
# Startup script: runs as root on every boot of the TPU VM.
# up.sh passes team10-image, team10-accelerator, team10-serve and team10-save as metadata.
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

wait "$pull"
touch /data/ready
