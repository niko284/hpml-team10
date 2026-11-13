export CLOUDSDK_CORE_PROJECT=hpml-project-514602

IMAGE=vllm/vllm-tpu:v0.33.0

# Forks cloned to /data/src on the VM for `serve --dev`; leave empty until they exist.
FORK_BRANCH=team10
VLLM_FORK=
TPU_INFERENCE_FORK=

PROFILES=(v5e v6e)

profile() {
  case "$1" in
    v5e) ZONE=us-west4-a ACCELERATOR=v5litepod-1 RUNTIME=v2-alpha-tpuv5-lite ;;
    v6e) ZONE=us-east5-a ACCELERATOR=v6e-1 RUNTIME=v2-alpha-tpuv6e ;;
    *) echo "unknown profile '$1' (expected: ${PROFILES[*]})" >&2; exit 1 ;;
  esac
}

owner() {
  local account
  account=$(gcloud config get-value account 2>/dev/null)
  [[ -n $account ]] || { echo "no gcloud account; run: gcloud auth login" >&2; return 1; }
  echo "${account%@*}"
}
