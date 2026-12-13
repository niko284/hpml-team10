#!/usr/bin/env bash
# Runs on a VM (TPU or GPU). Policy x concurrency sweep with a fresh server per run, so neither the
# prefix cache nor Continuum's learned tool latencies carry over. Every run uses the team10 vLLM fork
# (`serve --dev`); "baseline" is its default fcfs policy, which is upstream vLLM's LRU behavior.
#   bench/sweep.sh <sweep name> "<concurrencies>" [replay.py args...]
#   e.g. bench/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384
# env: MODEL (default Qwen3-4B), SERVE_ARGS (default "--max-model-len 16384"),
#      POLICIES (default "baseline continuum"), TRACE (default /data/traces/qwen3/sessions.jsonl.gz)
# Policies: baseline (LRU), continuum (static TTL, 2 s), continuum-cost (the paper's cost-based TTL,
#   needs PROFILE), continuum-ttl<X> (static TTL X s; ttl0 never pins), continuum-pinonly (2 s pins,
#   stock FCFS queue), continuum-cost-pressure (cost rule, holding cost grows with KV usage),
#   continuum-cost-release (cost rule, pins released before preempting).
#   Continuum options go to vLLM as --additional-config '{"continuum":{...}}':
#      HISTORY  warm tool-latency history for both Continuum policies (bench/data/tool_history/*.json)
#      PROFILE  prefill profile for continuum-cost (default /data/profiles/<accelerator>.json)
# Results: /data/results/runs/<sweep>/<policy>_c<N>/ (run_info.json, replay/summary.json, ...); `save` uploads.
set -euo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
name="${1:?usage: bench/sweep.sh <sweep name> \"<concurrencies>\" [replay.py args...]}"
concs="${2:?concurrencies, e.g. \"2 4 6\"}"
shift 2
MODEL="${MODEL:-Qwen3-4B}"
SERVE_ARGS="${SERVE_ARGS:---max-model-len 16384}"
POLICIES="${POLICIES:-baseline continuum}"
TRACE="${TRACE:-/data/traces/qwen3/sessions.jsonl.gz}"
[[ -f $TRACE ]] || { echo "no trace at $TRACE; run bench/prepare_traces.sh" >&2; exit 1; }

HISTORY="${HISTORY:-}"
PROFILE="${PROFILE:-/data/profiles/$(. /etc/team10.env; echo "$ACCELERATOR").json}"
[[ -z $HISTORY || -f $HISTORY ]] || { echo "no history file at $HISTORY" >&2; exit 1; }
if [[ " $POLICIES " == *" continuum-cost"* && ! -f $PROFILE ]]; then
  echo "continuum-cost needs a prefill profile; none at $PROFILE (bench/profile.sh, then copy to /data/profiles)" >&2
  exit 1
fi

# Continuum config as one JSON word (no spaces: it goes through word splitting below).
continuum_config() {  # $1 = ttl mode, $2 = extra JSON members (optional)
  local cfg="\"ttl\":\"$1\""
  [[ -z $HISTORY ]] || cfg+=",\"history\":\"$HISTORY\""
  [[ $1 != cost ]] || cfg+=",\"profile\":\"$PROFILE\""
  [[ -z ${2:-} ]] || cfg+=",$2"
  echo "--scheduling-policy continuum --additional-config {\"continuum\":{$cfg}}"
}

# Ablations and the memory-pressure variants need fork commit 387fe096 or later
# (CONTINUUM_PORT.md: queue, pin_release, hold_cost).
policy_args() {
  case $1 in
    baseline) ;;
    continuum) continuum_config static ;;
    continuum-cost) continuum_config cost ;;
    continuum-ttl*)
      [[ ${1#continuum-ttl} =~ ^(0|[1-9][0-9]*)([.][0-9]+)?$ ]] || return 1
       # fixed TTL X s (also the mean-latency cutoff); ttl0 = scheduling only
      continuum_config static "\"static_ttl\":${1#continuum-ttl}" ;;
    continuum-pinonly) continuum_config static '"queue":"fcfs"' ;;
    continuum-cost-pressure) continuum_config cost '"hold_cost":"pressure"' ;;
    continuum-cost-release) continuum_config cost '"pin_release":"before_preempt"' ;;
    *) echo "unknown policy $1" >&2; return 1 ;;
  esac
}

for policy in $POLICIES; do
  policy_args "$policy" >/dev/null || { echo "invalid policy: $policy" >&2; exit 1; }
done
for c in $concs; do
  for policy in $POLICIES; do
    run="$name/${policy}_c$c"
    out="/data/results/runs/$run/replay"
    echo "=== $run"
    # shellcheck disable=SC2086 # SERVE_ARGS / policy args are word lists
    [[ ! -e $out ]] || { echo "refusing to overwrite $out" >&2; exit 1; }
    opts=$(policy_args "$policy")
    trap 'serve stop' EXIT
    serve --dev --bg --run "$run" "$MODEL" $SERVE_ARGS $opts
    sudo docker exec -w "$bench" vllm python3 scripts/replay.py --trace "$TRACE" --model "$MODEL" \
      --concurrency "$c" --out "$out" --tag "${policy}_c$c" "$@" 2>&1 | grep -v '^ *"'
    serve stop
    trap - EXIT
  done
done
python3 "$bench/scripts/compare.py" "/data/results/runs/$name"
