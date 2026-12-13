#!/usr/bin/env bash
# Runs on the VM (TPU or GPU), installed as `serve` by vm_setup.sh.
# usage: serve [--dev] [--run NAME] [--bg] <model dir in /data/hf> [vllm serve args]
#        serve stop
#   e.g. serve --dev --run pilot/continuum_c4 Qwen3-4B --max-model-len 16384 --scheduling-policy continuum
#   --dev        run the team10 vLLM fork (TPU: mount /data/src forks over the image's editable installs;
#                GPU: the team10/vllm-gpu image fetch-src built). Without it: the stock image.
#   --run NAME   record this run in /data/results/runs/NAME (default: <date>-<model>); `save` uploads it
#   --steps      record synchronous calibration steps on a STEP_LOG_BUILD=1 VM
#   --bg         return once the server is healthy (or failed) instead of following its log
#   stop         stop gracefully (SIGINT), so Continuum writes scheduler_timestamps, and keep the log
# The model is served as <model dir> (e.g. Qwen3-4B) on port $PORT (default 8000), with prefix caching,
# cached-token counts in responses, and VLLM_SERVER_DEV_MODE=1 (/reset_prefix_cache, used by replay.py).
# Arguments after the model override these defaults.
set -euo pipefail
[[ $EUID -eq 0 ]] || exec sudo "$0" "$@"
source /etc/team10.env
PORT="${PORT:-8000}"

stop() {
  docker inspect vllm &>/dev/null || return 0
  local run
  run=$(docker inspect -f '{{index .Config.Labels "team10.run"}}' vllm 2>/dev/null || true)
  [[ $run == "<no value>" ]] && run=
  # SIGINT lets vLLM shut its engine down; Continuum's recorder writes on scheduler shutdown.
  if [[ $(docker inspect -f '{{.State.Running}}' vllm) == true ]]; then
    docker kill -s INT vllm >/dev/null
    timeout 90 docker wait vllm >/dev/null || echo "vllm did not exit within 90 s; forcing" >&2
  fi
  [[ -n $run && -d $run ]] && docker logs vllm > "$run/server.log" 2>&1
  docker rm -f vllm >/dev/null
  echo "stopped${run:+; run recorded in $run}"
}

if [[ ${1:-} == stop ]]; then
  stop
  exit 0
fi

dev=false
steps=false
bg=false
run_name=
while [[ ${1:-} == --* ]]; do
  case $1 in
    --dev) dev=true; shift ;;
    --steps) steps=true; shift ;;
    --bg) bg=true; shift ;;
    --run) run_name="${2:?--run needs a name}"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done

model="${1:?usage: serve [--dev] [--run NAME] [--bg] <model dir in /data/hf> [vllm serve args] | serve stop}"
shift
[[ -f /data/ready ]] || { echo "VM setup still running (/data/ready missing)" >&2; exit 1; }
[[ -d /data/hf/$model ]] || { echo "no model at /data/hf/$model" >&2; exit 1; }

image=$IMAGE
mounts=()
if $dev; then
  fork=$(cat /data/src/vllm/.team10-commit)
  [[ $fork =~ ^[0-9a-f]{40}$ ]] || { echo "invalid fork revision" >&2; exit 1; }
fi
if [[ $DEVICE == tpu ]]; then
  device_args=(--privileged -e VLLM_XLA_CACHE_PATH=/data/xla-cache)
  if $dev; then
    # The image has editable installs at these paths, so mounting over them swaps in the fork's code.
    for pkg in vllm tpu_inference; do
      [[ -d /data/src/$pkg ]] && mounts+=(-v "/data/src/$pkg:/workspace/$pkg")
    done
    (( ${#mounts[@]} )) || { echo "--dev: no forks in /data/src (shipped by infra/up.sh / infra/sync.sh)" >&2; exit 1; }
  fi
else
  device_args=(--gpus all --ipc=host -e PYTHONHASHSEED=0 -e CUBLAS_WORKSPACE_CONFIG=:4096:8)
  if [[ ${VLLM_BATCH_INVARIANT:-0} == 1 ]]; then
    device_args+=(-e VLLM_BATCH_INVARIANT=1)
  fi
  if $dev; then
    image=team10/vllm-gpu:${fork:0:12}
    docker image inspect "$image" &>/dev/null || { echo "--dev: no $image (built by fetch-src when the fork is shipped)" >&2; exit 1; }
    # Share compiled kernels between fresh processes on this VM only.
    # Never carry prefix-cache contents or scheduler state across runs.
    gpu_cache="/data/gpu-cache/$fork"
    device_args+=(-e "VLLM_CACHE_ROOT=$gpu_cache/vllm"
                  -e "TORCHINDUCTOR_CACHE_DIR=$gpu_cache/inductor"
                  -e "TRITON_CACHE_DIR=$gpu_cache/triton")
  fi
fi

stop >/dev/null

run="/data/results/runs/${run_name:-$(date +%Y%m%d-%H%M%S)-$model}"
mkdir -p "$run"
if $steps; then
  $dev && grep -q TEAM10_STEP_LOG /data/src/vllm/vllm/v1/engine/core.py ||
    { echo "step logging requires a STEP_LOG_BUILD=1 VM and --dev" >&2; exit 1; }
  device_args+=(-e "TEAM10_STEP_LOG=$run/engine_steps.jsonl")
  [[ " $* " == *" --no-async-scheduling "* ]] || set -- "$@" --no-async-scheduling
fi

serve_args=(--served-model-name "$model" --port "$PORT"
  --enable-prefix-caching --enable-prompt-tokens-details --generation-config vllm "$@")

# What this run used: device, image, shipped source commits, accelerator, arguments.
commit() { cat "/data/src/$1/.team10-commit" 2>/dev/null || true; }
gpu=$( [[ $DEVICE == gpu ]] && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true)
python3 - "$run/run_info.json" "$model" "$dev" "${serve_args[@]}" <<EOF
import json, socket, sys, time
out, model, dev, *args = sys.argv[1:]
dev = dev == "true"
json.dump({
    "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
    "storage_bucket": "${TEAM10_BUCKET:-gs://hpml-team10}",
    "device": "$DEVICE", "accelerator": "$ACCELERATOR", "gpu": "$gpu" or None,
    "batch_invariant": "${VLLM_BATCH_INVARIANT:-0}" == "1",
    "gpu_compiler_cache": "${gpu_cache:-}" or None,
    "gpu_environment": {"PYTHONHASHSEED":"0","CUBLAS_WORKSPACE_CONFIG":":4096:8"} if "$DEVICE" == "gpu" else None,
    "image": "$image", "image_id": "$(docker image inspect -f '{{.Id}}' "$image" 2>/dev/null)",
    "base_image": "$IMAGE",
    "base_image_digest": "$(docker image inspect -f '{{index .RepoDigests 0}}' "$IMAGE" 2>/dev/null)",
    "dev": dev,
    "vllm_fork_commit": "$(commit vllm)" or None if dev else None,
    "vllm_base_commit": "$VLLM_BASE" if dev else None,
    "tpu_inference_fork_commit": "$(commit tpu_inference)" or None if dev else None,
    "hpml_team10_commit": "$(commit hpml-team10)" or None,
    "model": model, "serve_args": args,
}, open(out, "w"), indent=2)
EOF

# VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS: with the default --shutdown-timeout 0 the API server
# force-kills the EngineCore right after SIGTERM, before the scheduler's shutdown writes
# scheduler_timestamps. Setting it gives the engine a teardown window (it exits when done).
docker run -d --name vllm --label "team10.run=$run" --net host --shm-size=16G \
  "${device_args[@]}" -v /data:/data "${mounts[@]}" \
  -e VLLM_SERVER_DEV_MODE=1 -e RUN_OUTPUT_DIR="$run" -e VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60 \
  --entrypoint vllm "$image" serve "/data/hf/$model" "${serve_args[@]}" >/dev/null

# Wait for the server; then record the cache config it actually chose (block size, KV blocks, ...).
wait_ready() {
  for _ in $(seq 1800); do
    if curl -sf "localhost:$PORT/health" >/dev/null; then
      curl -sf "localhost:$PORT/metrics" | grep '^vllm:cache_config_info' > "$run/cache_config_info.txt"
      return 0
    fi
    docker inspect -f '{{.State.Running}}' vllm 2>/dev/null | grep -q true || return 1
    sleep 2
  done
  return 1
}

echo "run: $run"
if $bg; then
  if wait_ready; then
    echo "ready on port $PORT"
  else
    echo "server failed to start; last log lines:" >&2
    docker logs --tail 30 vllm >&2
    exit 1
  fi
else
  wait_ready &>/dev/null &
  echo "vllm runs in the background: Ctrl-C only stops this log. Stop the server with: serve stop"
  exec docker logs -f vllm
fi
