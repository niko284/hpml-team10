#!/usr/bin/env bash
# Smoke test the 32k workload and engine step recorder. Never a timing-model input.
set -euo pipefail
source /etc/team10.env
name="${1:?unique name}_$ACCELERATOR"
seqs=${CALIB_MAX_SEQS:-256}
block=${CALIB_BLOCK_SIZE:-16}
[[ $seqs =~ ^(64|128|256)$ && $block =~ ^(16|32|64)$ ]] || exit 1
dir="/data/results/runs/$name/baseline"
[[ ! -e $dir ]] || exit 1
trap 'serve stop' EXIT
serve --dev --steps --bg --run "$name/baseline" Qwen3-4B \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
  --block-size "$block" --max-num-batched-tokens 2048 --max-num-seqs "$seqs"
python3 bench/scripts/check_tokens.py "$dir/tokens.json"
docker exec -w /data/src/hpml-team10/bench vllm python3 scripts/replay.py \
  --trace /data/traces/qwen3/sessions.jsonl.gz --source swebench \
  --num-sessions 2 --max-context 32768 --concurrency 2 --block-size "$block" \
  --max-output 4 --time-scale 0 --out "$dir/replay"
serve stop
python3 - "$dir" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
summary = json.loads((folder / "replay/summary.json").read_bytes())
lines = (folder / "engine_steps.jsonl").read_text().splitlines()
events = [json.loads(line) for line in lines]
steps = [s for s in events if "t0" in s]
if not steps or any(not s["t0"] <= s["ts"] <= s["tx"] <= s["tu"] for s in steps):
    raise RuntimeError("missing or invalid step timings")
if sum("add" in row for row in events) != 7 + summary["requests_ok"]:
    raise RuntimeError("request count mismatch")
print("Calibration smoke passed", len(steps), "steps")
PY
