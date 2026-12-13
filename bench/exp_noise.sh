#!/usr/bin/env bash
# Runs on a VM (TPU or GPU): run-to-run noise (bench/EXPERIMENTS.md, step 1). Repeats experiment 2's
# 16-agent TraceLab cell (LRU, Continuum static 2 s, Continuum cost-based) REPS times with identical
# settings (same sessions, same gap seed, same warm history), so the spread is system noise only.
# Repetitions are interleaved (r1: all policies, r2: all policies, ...) so slow drift hits every policy.
# Sweeps: <device>_noise_r<k> under /data/results/runs/; experiment 2's <device>_cost_tracelab/*_c16
# runs are the same cell (made before replay.py retried dropped keep-alive connections).
set -euo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
source /etc/team10.env
case $ACCELERATOR in
  v5litepod-1) dev=v5e ;;
  nvidia-l4) dev=l4 ;;
  *) dev=$ACCELERATOR ;;
esac
REPS="${REPS:-3}"
export SERVE_ARGS="--max-model-len 16384 --block-size 32 --num-gpu-blocks-override 1591"
[[ -f /data/profiles/$ACCELERATOR.json ]] || { echo "no prefill profile for $ACCELERATOR" >&2; exit 1; }

for r in $(seq 1 "$REPS"); do
  HISTORY="$bench/data/tool_history/tracelab_cap60.json" POLICIES="baseline continuum continuum-cost" \
    "$bench/sweep.sh" "${dev}_noise_r$r" "16" --num-sessions 48 --max-context 16384 \
    --gap-model data/gap_models/tracelab_claude_v0.0.1.json --gap-seed 0 --gap-cap 60
  save >/dev/null 2>&1
done
