#!/usr/bin/env bash
# Runs on a VM (TPU or GPU): the cost-model experiment (bench/EXPERIMENTS.md, experiment 2).
# LRU vs. Continuum static 2 s TTL vs. Continuum cost-based TTL (the paper's Eq. 2), both Continuum
# policies with a warm tool-latency history, at the matched KV cache of experiment 1.
#   A  recorded tool gaps   : continuum + continuum-cost at 12/16/8 agents (LRU reused from pilot_load)
#   B  TraceLab tool gaps   : baseline + continuum + continuum-cost at 12/16 agents (gaps capped at 60 s)
# Sweeps: <device>_cost_trace and <device>_cost_tracelab under /data/results/runs/ (device: v5e | l4).
# Uses /data/profiles/<accelerator>.json (synced from gs://hpml-team10/profiles), or profiles first.
set -euo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
source /etc/team10.env
case $ACCELERATOR in
  v5litepod-1) dev=v5e ;;
  nvidia-l4) dev=l4 ;;
  *) dev=$ACCELERATOR ;;
esac
export SERVE_ARGS="--max-model-len 16384 --block-size 32 --num-gpu-blocks-override 1591"
common=(--num-sessions 48 --max-context 16384)

# The cost rule needs this chip's prefill profile. If none was synced from gs://hpml-team10/profiles,
# measure it now on the same server settings (bench/profile.sh) and publish it for later runs.
profile=/data/profiles/$ACCELERATOR.json
if [[ ! -f $profile ]]; then
  "$bench/profile.sh" || { echo "profiling failed" >&2; exit 1; }
  cp "/data/results/runs/profile_$ACCELERATOR/prefill_profile.json" "$profile"
  gcloud storage cp "$profile" "${TEAM10_BUCKET:-gs://hpml-team10}/profiles/$ACCELERATOR.json"
  save >/dev/null 2>&1
fi

# A: recorded gaps (most < 2 s). Warm history from the trace's other sessions.
HISTORY="$bench/data/tool_history/trace.json" POLICIES="continuum continuum-cost" \
  "$bench/sweep.sh" "${dev}_cost_trace" "12 16 8" "${common[@]}"
save >/dev/null 2>&1

# B: TraceLab gaps, heavy-tailed (26% > 2 s). Warm history = fresh TraceLab draws (gap seed 1).
HISTORY="$bench/data/tool_history/tracelab_cap60.json" POLICIES="baseline continuum continuum-cost" \
  "$bench/sweep.sh" "${dev}_cost_tracelab" "12 16" "${common[@]}" \
  --gap-model data/gap_models/tracelab_claude_v0.0.1.json --gap-seed 0 --gap-cap 60
