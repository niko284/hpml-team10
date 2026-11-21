#!/usr/bin/env bash
# Runs on a VM (TPU or GPU). Produces the pre-tokenized replay trace /data/traces/<name>/sessions.jsonl.gz
# from LMCache Agentic Traces at the pinned revision (docs/DATA.md), inside the serving image, and records
# its content sha256 next to it. `save` uploads /data/traces, and later VMs sync it down instead.
# usage: bench/prepare_traces.sh [model dir in /data/hf, default Qwen3-4B] [trace name, default qwen3]
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env
model="${1:-Qwen3-4B}"
name="${2:-qwen3}"
bench="$(cd "$(dirname "$0")" && pwd)"
out=/data/traces/$name/sessions.jsonl.gz
dataset=/data/datasets/lmcache-agentic-traces
REVISION=6e043b9e89865df3aec19fd5679286b683bfd70e
# sha256 of the decompressed trace from the original RTX 5080 runs (Qwen3-4B, transformers 4.56.2).
GPU_PILOT_SHA=facf97c7bc718cb4551af537507cca2d128069df8fe24f8116998f6068caf516

if [[ -f $out ]]; then
  echo "$out exists (content sha256 $(cat "$out.sha256" 2>/dev/null || echo unknown)); delete it to rebuild"
  exit 0
fi
[[ -d /data/hf/$model ]] || { echo "no model at /data/hf/$model" >&2; exit 1; }
mkdir -p "$(dirname "$out")" "$dataset"

docker run --rm -v /data:/data -v "$bench:$bench" --entrypoint bash "$IMAGE" -c "
  set -e
  python3 -c 'import pyarrow' 2>/dev/null || python3 -m pip install -q pyarrow || uv pip install --system pyarrow
  python3 -c \"from huggingface_hub import snapshot_download
snapshot_download('sammshen/lmcache-agentic-traces', repo_type='dataset', revision='$REVISION',
                  local_dir='$dataset')\"
  cd $dataset/data && sha256sum -c - <<'EOF'
7d8fde279e899c0cd97e1b4b73dd2a0d76132c533e77ac1cdd310494710d7447  train-00000-of-00005.parquet
594c934498c9d099e75f9d3332feaaed3587b8b0b8eeb5063e79514cc2aedc8f  train-00001-of-00005.parquet
476b661879f28732bf5c56af4887666194b4f489a1128af59e58bdbfdf6d1ccc  train-00002-of-00005.parquet
ca61176d73e4de62e273983a44531ceeacb251405f8db3b92a791d9343e2c66f  train-00003-of-00005.parquet
a59fe71cf84ae0beb460cabb4edfd3e04f7da945c5d6777ae5df18716eceab71  train-00004-of-00005.parquet
EOF
  python3 $bench/scripts/prepare_traces.py --data-dir $dataset/data --tokenizer /data/hf/$model --out $out
  python3 -c 'import transformers; print(\"transformers\", transformers.__version__)' > $out.env
"

sha=$(zcat "$out" | sha256sum | cut -d' ' -f1)
echo "$sha" > "$out.sha256"
echo "$out: content sha256 $sha ($(cat "$out.env"))"
if [[ $sha == "$GPU_PILOT_SHA" ]]; then
  echo "identical to the RTX 5080 pilot trace"
else
  echo "differs from the RTX 5080 pilot trace (${GPU_PILOT_SHA:0:8}…), e.g. a newer chat template or tokenizer."
  echo "Use this trace for every GPU and TPU run from now on; replay.py records its sha256 in each summary."
fi
echo "run 'save' to upload it to gs://hpml-team10/traces"
