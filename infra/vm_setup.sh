#!/usr/bin/env bash
# Startup script: runs as root on every boot of a TPU or GPU VM.
# up.sh passes team10-* metadata: device, image, accelerator, src (code shipped to GCS), vllm-base,
# vllm-version, and the serve / save / fetch-src scripts.
set -euo pipefail
export HOME=/root  # startup scripts run without HOME; root's docker config must land in /root/.docker

md() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
DEVICE=$(md team10-device || echo tpu)
if [[ $DEVICE == tpu ]] && deadline=$(md team10-delete-after); then
  # Standard and Spot TPUs lack Flex Start's timeout. Arm cleanup before setup.
  zone=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)
  systemd-run --unit=team10-deadline --on-active="$deadline" \
    --setenv=HOME=/root "$(command -v gcloud)" compute tpus queued-resources delete \
    "$(md team10-name)" --zone="${zone##*/}" --force --quiet --async
fi
IMAGE=$(md team10-image)
ACCELERATOR=$(md team10-accelerator)
TEAM10_BUCKET=$(md team10-bucket || echo gs://hpml-team10)
[[ $TEAM10_BUCKET =~ ^gs://[a-z0-9][a-z0-9._-]+[a-z0-9]$ ]]
CACHE=
# Compiled programs only run on the chip and image that produced them.
[[ $DEVICE == tpu ]] && CACHE=$TEAM10_BUCKET/xla-cache/$ACCELERATOR/${IMAGE##*:}

rm -f /data/ready
mkdir -p /data/hf /data/xla-cache /data/results /data/traces /data/profiles /data/src
cat > /etc/team10.env <<EOF
export TEAM10_BUCKET=$TEAM10_BUCKET
DEVICE=$DEVICE
IMAGE=$IMAGE
CACHE=$CACHE
ACCELERATOR=$ACCELERATOR
VLLM_BASE=$(md team10-vllm-base || true)
VLLM_VERSION=$(md team10-vllm-version || true)
EOF
for cmd in serve save fetch-src; do
  md "team10-$cmd" > "/usr/local/bin/$cmd"
  chmod +x "/usr/local/bin/$cmd"
done

if [[ $DEVICE == gpu ]]; then
  # Ubuntu accelerator images ship the NVIDIA driver; add Docker and the NVIDIA container toolkit.
  command -v gcloud >/dev/null || snap install google-cloud-cli --classic
  if ! command -v nvidia-ctk >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
      gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -q
    apt-get install -y -q docker.io nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
  fi
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi

gcloud auth configure-docker us-west4-docker.pkg.dev --quiet

# Pull the image while the weights, cache and traces sync; all are network-bound.
docker pull --quiet "$IMAGE" &
pull=$!

# rsync errors on a missing source prefix: hf/ until weights are staged,
# and the cache until this accelerator + image has been saved once.
sync_down() {
  if gcloud storage ls "$1/" &>/dev/null; then
    gcloud storage rsync --recursive "$1" "$2"
  fi
}
model=$(md team10-model || true)
if [[ -n $model ]]; then
  mkdir -p "/data/hf/$model"
  sync_down "$TEAM10_BUCKET/hf/$model" "/data/hf/$model"
else
  sync_down "$TEAM10_BUCKET/hf" /data/hf
fi
sync_down "$TEAM10_BUCKET/traces" /data/traces
sync_down "$TEAM10_BUCKET/profiles" /data/profiles   # prefill profiles (<accelerator>.json) for continuum-cost
[[ -z $CACHE ]] || sync_down "$CACHE" /data/xla-cache

wait "$pull"

# Code shipped by up.sh: this repo and the vLLM fork (GPU: also builds team10/vllm-gpu).
src=$(md team10-src || true)
# shellcheck disable=SC2086 # one argument per shipped source
[[ -z $src ]] || /usr/local/bin/fetch-src ${src//;/ }

touch /data/ready

# Optional one-shot job from `AUTORUN=... infra/up.sh` (e.g. bench/profile.sh): runs once, after
# setup, in its own systemd unit (so it outlives this startup script) from /data/src/hpml-team10.
# PATH must include /snap/bin: gcloud (used by `save`) is a snap on these images.
# Its log goes to /data/results/autorun_<accelerator>[_<AUTORUN_NAME>].log and it ends with `save`,
# so results and log reach $TEAM10_BUCKET/results without anyone logging in. With AUTODELETE=1
# the VM then deletes itself (stops billing, frees the single GPU quota slot).
autorun=$(md team10-autorun || true)
if [[ -n $autorun && ! -f /data/autorun.started ]]; then
  touch /data/autorun.started
  printf '%s\n' "$autorun" > /data/autorun.sh
  label=$(md team10-autorun-name || true)
  delete_cmd=
  if [[ $(md team10-autodelete || true) == 1 ]]; then
    name=$(md team10-name)
    zone=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)
    zone=${zone##*/}
    if [[ $DEVICE == tpu ]]; then
      delete_cmd="gcloud alpha compute tpus queued-resources delete $name --zone=$zone --force --quiet --async || gcloud compute tpus queued-resources delete $name --zone=$zone --force --quiet --async"
    else
      delete_cmd="gcloud compute instances delete $name --zone=$zone --quiet"
    fi
  fi
  cat > /data/autorun_runner.sh <<EOF
#!/usr/bin/env bash
if ! mkdir /data/autorun.claimed; then
  echo "Duplicate autorun ignored" >&2
  exit 1
fi
log=/data/results/autorun_${ACCELERATOR}${label:+_$label}.log
cd /data/src/hpml-team10
{
  date -u
  echo "+ \$(cat /data/autorun.sh)"
  bash /data/autorun.sh
  echo "autorun exit status \$?"
  date -u
} > "\$log" 2>&1
/usr/local/bin/save >> "\$log" 2>&1
if [[ -n "$delete_cmd" ]]; then
  echo "autodelete at \$(date -u)" >> "\$log"
  /usr/local/bin/save >> /dev/null 2>&1
  $delete_cmd
fi
EOF
  # A service restart must never run a second job or delete a live worker.
  systemd-run --unit=team10-autorun --collect --property=RefuseManualStop=yes \
    --setenv=HOME=/root --setenv=TEAM10_BUCKET="$TEAM10_BUCKET" \
    --setenv=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin bash /data/autorun_runner.sh
fi
