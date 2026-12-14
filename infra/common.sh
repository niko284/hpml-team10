export CLOUDSDK_CORE_PROJECT=${TEAM10_PROJECT:-hpml-project-514602}
BUCKET=${TEAM10_BUCKET:-gs://hpml-team10}
[[ $BUCKET =~ ^gs://[a-z0-9][a-z0-9._-]+[a-z0-9]$ ]] || { echo "invalid TEAM10_BUCKET" >&2; return 1; }

# Code shipped to every VM (see ship): this repo at HEAD and the vLLM fork at VLLM_REF.
# Paths default to sibling checkouts of this repo; override with env vars.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_SRC="${VLLM_SRC-$ROOT/../vllm}"
VLLM_REF="${VLLM_REF:-unified}"
# Upstream vLLM commit the fork branches from: the vLLM inside the TPU image. GPU VMs install
# this commit's prebuilt CUDA kernels under the fork's Python code.
VLLM_BASE=7b77ed581d92fa14e34ab43344837bb1ca1b4257
VLLM_BASE_VERSION=0.33.0rc1.dev430
TPU_INFERENCE_SRC="${TPU_INFERENCE_SRC-}"   # optional tpu-inference checkout
TPU_INFERENCE_REF="${TPU_INFERENCE_REF:-team10}"

# vllm/vllm-tpu:v0.33.0
TPU_IMAGE=vllm/vllm-tpu@sha256:86b343daa7245585b18b93aeeb8d1945d796aa0a0136cd546c92fbb569f27ac1
# Same torch / CUDA libraries as VLLM_BASE (requirements/cuda.txt match); CUDA 13.0, so driver >= 580.
# vllm/vllm-openai:v0.33.0
GPU_IMAGE=vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
GPU_OS_IMAGE_FAMILY=ubuntu-accelerator-2404-amd64-with-nvidia-580
GPU_OS_IMAGE_PROJECT=ubuntu-os-accelerator-images

PROFILES=(v5e v6e l4 a100)

# VMs get internal IPs only, so a profile's regions need Cloud NAT (image pulls, pip, Hugging Face);
# TPU regions also need Private Google Access on the default subnet. NAT exists in us-west4,
# us-east5 and us-east4. ZONES: GPU VMs try them in order (zones run out of GPUs); ZONE = first.
profile() {
  case "$1" in
    v5e)  DEVICE=tpu ZONES=("${V5E_ZONE:-us-west4-a}") ACCELERATOR=v5litepod-1 RUNTIME=v2-alpha-tpuv5-lite IMAGE=$TPU_IMAGE ;;
    v6e)  DEVICE=tpu ZONES=("${V6E_ZONE:-us-east5-a}") ACCELERATOR=v6e-1 RUNTIME=v2-alpha-tpuv6e IMAGE=$TPU_IMAGE ;;
    l4)   DEVICE=gpu ACCELERATOR=nvidia-l4 MACHINE=g2-standard-8 IMAGE=$GPU_IMAGE
          ZONES=(us-west4-a us-west4-c us-east4-a us-east4-c us-central1-a us-central1-b us-central1-c
                 us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c) ;;
    a100) DEVICE=gpu ZONES=(us-west4-b) ACCELERATOR=nvidia-tesla-a100 MACHINE=a2-highgpu-1g IMAGE=$GPU_IMAGE ;;
    *) echo "unknown profile '$1' (expected: ${PROFILES[*]})" >&2; exit 1 ;;
  esac
  if [[ $DEVICE == gpu && -n ${GPU_ZONE:-} ]]; then
    [[ " ${ZONES[*]} " == *" $GPU_ZONE "* ]] || { echo "unsupported GPU zone" >&2; return 1; }
    ZONES=("$GPU_ZONE")
  fi
  ZONE=${ZONES[0]}
}

owner() {
  local account
  account=$(gcloud config get-value account 2>/dev/null)
  [[ -n $account ]] || { echo "no gcloud account; run: gcloud auth login" >&2; return 1; }
  echo "${account%@*}"
}

# Upload `git archive` of a commit to $BUCKET/src/<name>/<sha>.tar.gz (once) and print the URL.
# Only committed code is shipped; VMs record the sha with every run.
ship() {  # $1 = git checkout, $2 = ref, $3 = name
  local sha url
  git -C "$1" rev-parse --git-dir &>/dev/null ||
    { echo "no git checkout at $1 (set VLLM_SRC / TPU_INFERENCE_SRC, or to '' to skip)" >&2; exit 1; }
  sha=$(git -C "$1" rev-parse --verify "$2^{commit}")
  [[ -z $(git -C "$1" status --porcelain --untracked-files=no) ]] ||
    echo "warning: uncommitted changes in $1 are not shipped (using $2 = ${sha:0:9})" >&2
  url="$BUCKET/src/$3/$sha.tar.gz"
  if ! gcloud storage ls "$url" &>/dev/null; then
    git -C "$1" archive --format=tar.gz "$sha" | gcloud storage cp --quiet - "$url" >&2
  fi
  echo "$url"
}

# `fetch-src` arguments for everything that should be on a VM, e.g. hpml-team10=gs://...
# Fails (non-zero, nothing printed) if any source cannot be shipped: bash ignores `set -e` inside
# command substitutions, so every ship result is checked explicitly.
unified_revision() (
  set -euo pipefail
  tmp=$(mktemp -d) || exit 1
  trap 'rm -f "$tmp/index"; rmdir "$tmp"' EXIT
  export GIT_INDEX_FILE="$tmp/index"
  git -C "$VLLM_SRC" read-tree "$VLLM_BASE" || exit 1
  git -C "$VLLM_SRC" apply --cached --whitespace=nowarn - < "$ROOT/patches/team10.patch" || exit 1
  if [[ ${STEP_LOG_BUILD:-0} == 1 ]]; then
    git -C "$VLLM_SRC" apply --cached - < "$ROOT/patches/step_log.patch" || exit 1
  fi
  tree=$(git -C "$VLLM_SRC" write-tree) || exit 1
  export GIT_AUTHOR_NAME=Team10 GIT_COMMITTER_NAME=Team10
  export GIT_AUTHOR_EMAIL=team10@localhost GIT_COMMITTER_EMAIL=team10@localhost
  export GIT_AUTHOR_DATE="2026-12-13T00:00:00Z" GIT_COMMITTER_DATE="2026-12-13T00:00:00Z"
  git -C "$VLLM_SRC" commit-tree "$tree" -p "$VLLM_BASE" -m "Team10 unified serving build"
)

ship_all() {
  local out url
  url=$(ship "$ROOT" HEAD hpml-team10) && [[ -n $url ]] || return 1
  out="hpml-team10=$url"
  if [[ -n $VLLM_SRC ]]; then
    if [[ $VLLM_REF == unified ]]; then
      VLLM_REF=$(unified_revision) || return 1
    fi
    url=$(ship "$VLLM_SRC" "$VLLM_REF" vllm) && [[ -n $url ]] || return 1
    out+=" vllm=$url"
  fi
  if [[ -n $TPU_INFERENCE_SRC ]]; then
    url=$(ship "$TPU_INFERENCE_SRC" "$TPU_INFERENCE_REF" tpu_inference) && [[ -n $url ]] || return 1
    out+=" tpu_inference=$url"
  fi
  echo "$out"
}

# The infra/ scripts create and manage VMs from your own machine (they need git checkouts and
# your gcloud identity). On a VM, gcloud acts as the VM's service account and there is no .git.
not_on_vm() {
  if [[ -f /etc/team10.env ]]; then
    echo "this is a team10 VM; run infra/$(basename "$0") from your own machine" >&2
    exit 1
  fi
}

# Find a VM by name across profiles and their zones; sets ZONE and DEVICE.
find_vm() {  # $1 = name
  local p z
  for p in "${PROFILES[@]}"; do
    profile "$p"
    for z in "${ZONES[@]}"; do
      ZONE=$z
      if [[ $DEVICE == tpu ]]; then
        gcloud alpha compute tpus tpu-vm list --zone="$ZONE" --format='value(name.basename())' 2>/dev/null | grep -qx "$1" && return 0
      else
        gcloud compute instances list --zones="$ZONE" --format='value(name)' 2>/dev/null | grep -qx "$1" && return 0
      fi
    done
  done
  return 1
}

vm_ssh() {  # $1 = name, rest = gcloud ssh flags; needs find_vm first
  local name=$1; shift
  if [[ $DEVICE == tpu ]]; then
    gcloud alpha compute tpus tpu-vm ssh "$name" --zone="$ZONE" --tunnel-through-iap "$@"
  else
    gcloud compute ssh "$name" --zone="$ZONE" --tunnel-through-iap "$@"
  fi
}
