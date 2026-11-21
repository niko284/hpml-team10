#!/bin/bash
# Start / stop a vllm-continuum server in the background, tracked by a pid file.
#   scripts/serve.sh start <run_name> [extra vllm serve args...]
#   scripts/serve.sh stop
# Logs go to logs/<run_name>.log; Continuum's scheduler_timestamps go to runs/<run_name>/
# (written on graceful shutdown, so always use `stop`).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDFILE="$ROOT/logs/server.pid"
MODEL="${MODEL:-Qwen/Qwen3-4B}"
PORT="${PORT:-8000}"

case "${1:-}" in
start)
  name="$2"; shift 2
  [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && { echo "server already running (pid $(cat "$PIDFILE"))"; exit 1; }
  mkdir -p "$(dirname "$ROOT/logs/$name.log")" "$ROOT/runs/$name"
  source "$ROOT/.venv/bin/activate"
  HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" RUN_OUTPUT_DIR="$ROOT/runs/$name" VLLM_SERVER_DEV_MODE=1 \
    nohup vllm serve "$MODEL" --served-model-name "$MODEL" --port "$PORT" \
      --max-model-len "${MAX_LEN:-16384}" --gpu-memory-utilization 0.90 --enable-prefix-caching \
      --generation-config vllm --enable-prompt-tokens-details \
      "$@" > "$ROOT/logs/$name.log" 2>&1 &
  echo $! > "$PIDFILE"
  for _ in $(seq 300); do
    curl -sf "localhost:$PORT/health" >/dev/null && { echo "READY ($name, pid $(cat "$PIDFILE"))"; exit 0; }
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "server exited; see logs/$name.log"; tail -20 "$ROOT/logs/$name.log"; exit 1; }
    sleep 1
  done
  echo "timed out waiting for server"; exit 1 ;;
stop)
  [[ -f "$PIDFILE" ]] || { echo "no pid file"; exit 0; }
  pid="$(cat "$PIDFILE")"
  kill -INT "$pid" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && { echo "forcing kill"; kill -9 "$pid"; }
  rm -f "$PIDFILE"; echo "stopped" ;;
*) echo "usage: $0 start <run_name> [vllm args...] | stop"; exit 1 ;;
esac
