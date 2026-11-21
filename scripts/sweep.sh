#!/bin/bash
# Policy x concurrency sweep; fresh server per run so neither the prefix cache
# nor Continuum's learned tool latencies carry over between runs.
#   scripts/sweep.sh <sweep_name> "<concurrencies>" [extra replay.py args...]
# e.g. scripts/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384
# Runs from the repo root so recorded paths are repo-relative.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
name="$1"; concs="$2"; shift 2
declare -A POLICY_ARGS=([baseline]="" [continuum]="--scheduling-policy continuum")

for c in $concs; do
  for policy in baseline continuum; do
    run="$name/${policy}_c$c"
    echo "=== $run"
    # shellcheck disable=SC2086
    scripts/serve.sh start "$run" ${POLICY_ARGS[$policy]} || continue
    .venv/bin/python -I scripts/replay.py --concurrency "$c" \
      --out "runs/$run/replay" --tag "${policy}_c$c" "$@" 2>&1 | grep -v "^ *\""
    scripts/serve.sh stop
  done
done
.venv/bin/python -I scripts/compare.py "runs/$name"
