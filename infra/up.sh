#!/usr/bin/env bash
# Create a VM: TPU (v5e, v6e) as a flex-start queued resource, GPU (l4, a100) as a Compute Engine VM.
# Both are deleted after max-run-duration. Ships this repo (HEAD) and the vLLM fork to GCS first.
# Optional: AUTORUN="<command>" runs once on the VM after setup (e.g. AUTORUN=bench/profile.sh).
set -euo pipefail
cd "$(dirname "$0")"
source common.sh
not_on_vm

profile "${1:?usage: up.sh <v5e|v6e|l4|a100> [max-run-duration, default 4h]}"
# VM_SUFFIX=x gives a second VM of the same profile its own name (<owner>-<profile>-x).
name="$(owner)-$1${VM_SUFFIX:+-$VM_SUFFIX}"
duration="${2:-4h}"

src=$(ship_all) || { echo "could not ship the code to GCS; nothing was created" >&2; exit 1; }
metadata="team10-device=$DEVICE,team10-image=$IMAGE,team10-accelerator=$ACCELERATOR"
metadata+=",team10-src=${src// /;},team10-vllm-base=$VLLM_BASE,team10-vllm-version=$VLLM_BASE_VERSION"
metadata+=",team10-name=$name,team10-bucket=$BUCKET"
if [[ -n ${STAGE_MODEL:-} ]]; then
  [[ $STAGE_MODEL =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || exit 1
  metadata+=",team10-model=$STAGE_MODEL"
fi
files="startup-script=vm_setup.sh,team10-serve=serve.sh,team10-save=save.sh,team10-fetch-src=fetch_src.sh"
# AUTORUN="bench/profile.sh" infra/up.sh ...: the VM runs it once after setup, then `save`
# (log: gs://hpml-team10/results/autorun_<accelerator>[_<AUTORUN_NAME>].log). With AUTODELETE=1
# the VM deletes itself afterwards. See vm_setup.sh.
if [[ -n ${AUTORUN:-} ]]; then
  autorun_file=$(mktemp)
  printf '%s\n' "$AUTORUN" > "$autorun_file"
  files+=",team10-autorun=$autorun_file"
  echo "autorun after setup: $AUTORUN"
  [[ -z ${AUTORUN_NAME:-} ]] || metadata+=",team10-autorun-name=$AUTORUN_NAME"
  if [[ ${AUTODELETE:-0} == 1 ]]; then
    metadata+=",team10-autodelete=1"
    echo "the VM deletes itself after the job and its save"
  fi
fi

create_tpu_vm() {
  local allocation=(--provisioning-model=flex-start --max-run-duration="$duration")
  if [[ ${SPOT:-0} == 1 || ${TPU_STANDARD:-0} == 1 ]]; then
    [[ ${AUTODELETE:-0} == 1 && -n ${AUTORUN:-} && $duration =~ ^[1-9][0-9]*h$ ]] || return 1
    allocation=(--valid-until-duration="${TPU_QUEUE_WAIT:-20m}")
    if [[ ${SPOT:-0} == 1 ]]; then
      allocation+=(--provisioning-model=spot)
    fi
    metadata+=",team10-delete-after=$duration"
  fi
  gcloud alpha compute tpus queued-resources create "$name" \
    --node-id="$name" \
    --zone="$ZONE" \
    --accelerator-type="$ACCELERATOR" \
    --runtime-version="$RUNTIME" \
    "${allocation[@]}" \
    --internal-ips \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --metadata="$metadata" \
    --metadata-from-file="$files"

  local state
  while true; do
    state=$(gcloud alpha compute tpus queued-resources describe "$name" --zone="$ZONE" --format='value(state.state)')
    case $state in
      ACTIVE) break ;;
      FAILED|SUSPENDING|SUSPENDED|EXPIRED) echo "$name: $state; check cleanup with infra/down.sh" >&2; exit 1 ;;
    esac
    echo "$name: $state"
    sleep 30
  done
}

create_gpu_vm() {
  local extra=()
  if [[ ${SPOT:-0} == 1 ]]; then
    extra+=(--provisioning-model=SPOT --no-restart-on-failure)
  elif [[ -n ${GPU_FLEX_WAIT:-} ]]; then
    extra+=(--provisioning-model=FLEX_START --request-valid-for-duration="$GPU_FLEX_WAIT" --no-restart-on-failure)
  fi
  gcloud compute instances create "$name" \
    "${extra[@]}" \
    --zone="$ZONE" \
    --machine-type="$MACHINE" \
    --accelerator="type=$ACCELERATOR,count=1" \
    --image-family="$GPU_OS_IMAGE_FAMILY" \
    --image-project="$GPU_OS_IMAGE_PROJECT" \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-balanced \
    --maintenance-policy=TERMINATE \
    --max-run-duration="$duration" \
    --instance-termination-action=DELETE \
    --no-address \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --metadata="$metadata" \
    --metadata-from-file="$files"
}

if [[ $DEVICE == tpu ]]; then
  create_tpu_vm
else
  # GPUs run out per zone (ZONE_RESOURCE_POOL_EXHAUSTED); try the profile's zones in order.
  # VMs have internal IPs only, so skip regions without Cloud NAT (setup could not download anything).
  # tr -d '\r': gcloud on Windows ends lines with CRLF, which made every region look NAT-less.
  nat_regions=" $(gcloud compute routers list --format='value(region.basename())' | tr -d '\r' | tr '\n' ' ') "
  created=false
  for ZONE in "${ZONES[@]}"; do
    if [[ $nat_regions != *" ${ZONE%-*} "* ]]; then
      echo "skipping $ZONE: no Cloud NAT in ${ZONE%-*} (create one: see README "Machines")"
      continue
    fi
    echo "trying $ZONE"
    if out=$(create_gpu_vm 2>&1); then
      created=true
      break
    fi
    if ! grep -q -E "RESOURCE_POOL_EXHAUSTED|does not have enough resources" <<<"$out"; then
      echo "$out" >&2
      exit 1
    fi
    echo "  $ZONE: no $ACCELERATOR available right now"
  done
  $created || { echo "no zone in ${ZONES[*]} has a $ACCELERATOR free; try again later" >&2; exit 1; }
fi

echo "$name is up in $ZONE. Setup is finished once /data/ready exists on the VM (a GPU's first boot also installs the fork)."
echo "connect: infra/ssh.sh $name    then on the VM: serve --dev Qwen3-4B --max-model-len 8192  (stop: serve stop)"
