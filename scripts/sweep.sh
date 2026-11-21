#!/bin/bash
# Policy x concurrency sweep; fresh server per run so neither the prefix cache
# nor Continuum's learned tool latencies carry over between runs.
#   scripts/sweep.sh <sweep_name> "<concurrencies>" [extra replay.py args...]
# e.g. scripts/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
name="$1"; concs="$2"; shift 2
declare -A POLICY_ARGS=([baseline]="" [continuum]="--scheduling-policy continuum")

for c in $concs; do
  for policy in baseline continuum; do
    run="$name/${policy}_c$c"
    echo "=== $run"
    # shellcheck disable=SC2086
    "$ROOT/scripts/serve.sh" start "$run" ${POLICY_ARGS[$policy]} || continue
    "$ROOT/.venv/bin/python" -I "$ROOT/scripts/replay.py" --concurrency "$c" \
      --out "$ROOT/runs/$run/replay" --tag "${policy}_c$c" "$@" 2>&1 | grep -v "^ *\""
    "$ROOT/scripts/serve.sh" stop
  done
done
"$ROOT/.venv/bin/python" -I "$ROOT/scripts/compare.py" "$ROOT/runs/$name"
