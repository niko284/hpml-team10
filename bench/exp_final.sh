#!/usr/bin/env bash
# Runs on a VM (TPU or GPU): steps 2 (pinning vs. scheduling) and 3 (memory pressure) of the final
# results plan (bench/EXPERIMENTS.md). Needs the vLLM fork at 387fe096 or later.
# Repetitions are the outer loop, so every finished repetition is a complete set; `save` after each
# cell. Sweeps: <device>_final_r<k>_<A|B>/<policy>_c<N>  (A = recorded gaps, B = TraceLab gaps).
#
# PLAN: cells "<regime>:<agents>:<policies>" separated by ";". Defaults (the trimmed plan, ~3 h each):
#   v5e  B16: TTL 0, pin only, TTL 0.5 s, cost + pressure, cost + release; 3 reps. LRU, 2 s and
#        cost at B16 come from bench/exp_noise.sh (same cell, 3 reps).
#   l4   B16: LRU, TTL 0, cost; 2 reps.
# FULL=1 selects the handoff's full grid instead (~22 h on v5e, ~17 h on L4).
# REPS (default per device), FIRST_REP (default 1) to resume after a stopped VM.
set -euo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
source /etc/team10.env
case $ACCELERATOR in
  v5litepod-1) dev=v5e ;;
  nvidia-l4) dev=l4 ;;
  *) dev=$ACCELERATOR ;;
esac

step2_16="baseline continuum-ttl0 continuum continuum-cost continuum-pinonly continuum-ttl0.25 continuum-ttl0.5 continuum-ttl1 continuum-ttl4"
step2_8="baseline continuum-ttl0 continuum continuum-cost"
step3="baseline continuum continuum-cost continuum-cost-pressure continuum-cost-release"
if [[ ${FULL:-0} == 1 ]]; then
  case $dev in
    v5e) default_plan="B:16:$step2_16 continuum-cost-pressure continuum-cost-release;B:8:$step2_8 continuum-cost-pressure continuum-cost-release;B:24:$step3;A:16:$step3;A:8:$step3;A:24:$step3" ;;
    *) default_plan="B:16:$step2_16;B:8:$step2_8" ;;
  esac
  default_reps=3
else
  case $dev in
    v5e) default_plan="B:16:continuum-ttl0 continuum-pinonly continuum-ttl0.5 continuum-cost-pressure continuum-cost-release"; default_reps=3 ;;
    *) default_plan="B:16:baseline continuum-ttl0 continuum-cost"; default_reps=2 ;;
  esac
fi
PLAN="${PLAN:-$default_plan}"
REPS="${REPS:-$default_reps}"
FIRST_REP="${FIRST_REP:-1}"

export SERVE_ARGS="--max-model-len 16384 --block-size 32 --num-gpu-blocks-override 1591"
[[ -f /data/profiles/$ACCELERATOR.json ]] || { echo "no prefill profile for $ACCELERATOR" >&2; exit 1; }
common=(--num-sessions 48 --max-context 16384)
tracelab=(--gap-model data/gap_models/tracelab_claude_v0.0.1.json --gap-seed 0 --gap-cap 60)

IFS=';' read -r -a cells <<<"$PLAN"
echo "plan ($REPS reps from r$FIRST_REP):"; printf '  %s\n' "${cells[@]}"
for r in $(seq "$FIRST_REP" "$REPS"); do
  for cell in "${cells[@]}"; do
    IFS=':' read -r regime agents policies <<<"$cell"
    case $regime in
      A) HISTORY="$bench/data/tool_history/trace.json"; extra=() ;;
      B) HISTORY="$bench/data/tool_history/tracelab_cap60.json"; extra=("${tracelab[@]}") ;;
      *) echo "unknown regime '$regime' in cell '$cell'" >&2; exit 1 ;;
    esac
    HISTORY=$HISTORY POLICIES="$policies" \
      "$bench/sweep.sh" "${dev}_final_r${r}_$regime" "$agents" "${common[@]}" "${extra[@]}"
    save >/dev/null 2>&1
  done
done
