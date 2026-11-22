#!/usr/bin/env bash
# Runs on the VM, installed as `fetch-src` by vm_setup.sh. Installs code shipped by infra/up.sh or
# infra/sync.sh into /data/src/<name>; the commit is kept in /data/src/<name>/.team10-commit.
# usage: fetch-src <name>=gs://hpml-team10/src/<name>/<sha>.tar.gz ...   (name: hpml-team10 | vllm | tpu_inference)
# GPU: builds the serving image team10/vllm-gpu:<fork sha> unless it exists. TPU: `serve --dev`
# mounts /data/src/vllm over the image's editable install.
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env

# The fork is VLLM_BASE plus Python-only changes, so: install VLLM_BASE's published wheel (all
# compiled CUDA kernels; CUDA 13.0, like the base image), then copy the fork's .py files over it.
build_gpu_image() {  # $1 = fork sha
  local tag=team10/vllm-gpu:${1:0:12}
  echo "building $tag (vLLM fork ${1:0:12} over the ${VLLM_BASE:0:9} wheel)"
  docker rm -f team10-build &>/dev/null || true
  docker run --name team10-build --gpus all -v /data:/data --entrypoint bash -e BASE="$VLLM_BASE" "$IMAGE" -c '
    set -euo pipefail
    index="https://wheels.vllm.ai/$BASE/vllm/"
    rel=$(curl -fsSL "$index" | grep -o "href=\"[^\"]*x86_64\.whl\"" | head -1 | sed -E "s#^href=\"(\.\./)*##; s#\"\$##")
    [[ -n $rel ]] || { echo "no x86_64 wheel listed at $index" >&2; exit 1; }
    whl="/tmp/$(basename "${rel//%2B/+}")"
    echo "downloading https://wheels.vllm.ai/$rel"
    curl -fsSL -o "$whl" "https://wheels.vllm.ai/$rel"
    uv pip install --system "$whl"
    site=$(python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
    cd /data/src/vllm
    find vllm -name "*.py" -print0 | tar --null -cf - -T - | tar -xf - -C "$site"
    cd /   # python -c imports from the current directory first: check the installed package
    # CUDA kernels live in _C_stable_libtorch / _moe_C_stable_libtorch (no vllm._C on CUDA builds).
    python3 -c "import vllm, vllm._C_stable_libtorch, vllm._moe_C_stable_libtorch, vllm.v1.core.estimate_with_func; print(\"vllm\", vllm.__version__, \"from\", vllm.__file__)"'
  docker commit --change 'ENTRYPOINT []' --change 'CMD []' team10-build "$tag" >/dev/null
  docker tag "$tag" team10/vllm-gpu:latest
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
  else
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
  fi
  if [[ $name == vllm && $DEVICE == gpu ]] && ! docker image inspect "team10/vllm-gpu:${sha:0:12}" &>/dev/null; then
    build_gpu_image "$sha"
  fi
done
