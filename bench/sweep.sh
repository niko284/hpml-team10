#!/usr/bin/env bash
# Runs on a VM (TPU or GPU). Policy x concurrency sweep with a fresh server per run, so neither the
# prefix cache nor Continuum's learned tool latencies carry over. Every run uses the team10 vLLM fork
# (`serve --dev`); "baseline" is its default fcfs policy, which is upstream vLLM's LRU behavior.
#   bench/sweep.sh <sweep name> "<concurrencies>" [replay.py args...]
#   e.g. bench/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384
# env: MODEL (default Qwen3-4B), SERVE_ARGS (default "--max-model-len 16384"),
#      POLICIES (default "baseline continuum"), TRACE (default /data/traces/qwen3/sessions.jsonl.gz)
# Results: /data/results/runs/<sweep>/<policy>_c<N>/ (run_info.json, replay/summary.json, ...); `save` uploads.
set -uo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
name="${1:?usage: bench/sweep.sh <sweep name> \"<concurrencies>\" [replay.py args...]}"
concs="${2:?concurrencies, e.g. \"2 4 6\"}"
shift 2
MODEL="${MODEL:-Qwen3-4B}"
SERVE_ARGS="${SERVE_ARGS:---max-model-len 16384}"
POLICIES="${POLICIES:-baseline continuum}"
TRACE="${TRACE:-/data/traces/qwen3/sessions.jsonl.gz}"
[[ -f $TRACE ]] || { echo "no trace at $TRACE; run bench/prepare_traces.sh" >&2; exit 1; }

policy_args() {
  case $1 in
    baseline) ;;
    continuum) echo "--scheduling-policy continuum" ;;
    *) echo "unknown policy $1" >&2; return 1 ;;
  esac
}

for c in $concs; do
  for policy in $POLICIES; do
    run="$name/${policy}_c$c"
    out="/data/results/runs/$run/replay"
    echo "=== $run"
    # shellcheck disable=SC2086 # SERVE_ARGS / policy args are word lists
    serve --dev --bg --run "$run" "$MODEL" $SERVE_ARGS $(policy_args "$policy") || continue
    sudo docker exec -w "$bench" vllm python3 scripts/replay.py --trace "$TRACE" --model "$MODEL" \
      --concurrency "$c" --out "$out" --tag "${policy}_c$c" "$@" 2>&1 | grep -v '^ *"'
    serve stop
  done
done
python3 "$bench/scripts/compare.py" "/data/results/runs/$name"
