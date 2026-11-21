#!/usr/bin/env bash
# Runs on the VM, installed as `fetch-src` by vm_setup.sh. Installs code shipped by infra/up.sh or
# infra/sync.sh into /data/src/<name>; the commit is kept in /data/src/<name>/.team10-commit.
# usage: fetch-src <name>=gs://hpml-team10/src/<name>/<sha>.tar.gz ...   (name: hpml-team10 | vllm | tpu_inference)
# GPU: after a new vLLM fork, rebuilds the serving image team10/vllm-gpu (fork's Python + VLLM_BASE's
# prebuilt CUDA kernels). TPU: `serve --dev` mounts /data/src/vllm over the image's editable install.
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

build_gpu_image() {  # $1 = fork sha
  echo "building team10/vllm-gpu:${1:0:12} (vLLM fork ${1:0:12} on ${VLLM_BASE:0:9} kernels)"
  docker rm -f team10-build &>/dev/null || true
  # The editable install unpacks the base commit's compiled extensions into /data/src/vllm/vllm/.
  docker run --name team10-build --gpus all -v /data:/data --entrypoint bash \
    -e VLLM_USE_PRECOMPILED=1 -e VLLM_PRECOMPILED_WHEEL_COMMIT="$VLLM_BASE" \
    -e SETUPTOOLS_SCM_PRETEND_VERSION="$(vllm_version "$1")" "$IMAGE" -c '
      set -e
      uv pip install --system "setuptools>=77.0.3,<81" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel jinja2 cmake ninja
      cd /data/src/vllm && uv pip install --system --no-build-isolation -e .
      python3 -c "import vllm, vllm._C; print(\"vllm\", vllm.__version__, \"from\", vllm.__file__)"'
  docker commit --change 'ENTRYPOINT []' --change 'CMD []' team10-build "team10/vllm-gpu:${1:0:12}" >/dev/null
  docker tag "team10/vllm-gpu:${1:0:12}" team10/vllm-gpu:latest
  docker rm team10-build >/dev/null
}

vllm_version() {  # PEP 440 version for the fork: base version + base and fork commits
  echo "${VLLM_VERSION}+g${VLLM_BASE:0:9}.team10.${1:0:9}"
}

for arg in "$@"; do
  name=${arg%%=*}
  url=${arg#*=}
  sha=$(basename "$url" .tar.gz)
  dir=/data/src/$name
  if [[ $(cat "$dir/.team10-commit" 2>/dev/null) == "$sha" ]]; then
    echo "$name: ${sha:0:12} already installed"
    continue
  fi
  rm -rf "$dir.new"
  mkdir -p "$dir.new"
  gcloud storage cat "$url" | tar -xz -C "$dir.new"
  echo "$sha" > "$dir.new/.team10-commit"
  if [[ $name == vllm ]]; then
    # setuptools-scm writes this from git at build time; an archive has no .git.
    v=$(vllm_version "$sha")
    printf '__version__ = version = "%s"\n__version_tuple__ = version_tuple = (%s, %s, "%s")\n' \
      "$v" "$(cut -d. -f1 <<<"$v")" "$(cut -d. -f2 <<<"$v")" "${v#*.*.}" > "$dir.new/vllm/_version.py"
  fi
  rm -rf "$dir"
  mv "$dir.new" "$dir"
  chmod -R a+rwX "$dir"
  echo "$name: ${sha:0:12} installed in $dir"
  if [[ $name == vllm && $DEVICE == gpu ]]; then
    build_gpu_image "$sha"
  fi
done
