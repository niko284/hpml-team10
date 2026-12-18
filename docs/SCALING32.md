# Concurrency and KV capacity at 32K

This campaign measures how policy gains change with client concurrency, shared KV capacity and achieved decode batch sizes on SWE-bench, GAIA and Codex. All outputs here are CPU simulations. No paid resources are launched by these scripts.

## Read the results

- `progress.txt` reports completed validations, active jobs and failures. The report refreshes every 12 seconds.
- `simulation_plan.csv` identifies each configuration. `validated_simulations.csv` contains one row per checked run. `three_seed_results.csv` appears once a full three-seed comparison exists. Close any spreadsheet that blocks file replacement to allow the next update.
- `pilot_pressure.csv` reports the 12 seed-0 references. `pressure_controls.csv` appears as all candidate budgets become available for each setting. It reports the nearest pilot budget and whether seeds 2 and 3 each reproduce pressure within 10% of the historical target. A single available budget can still miss the target.
- The primary outcome is the percentage improvement in mean JCT over the corresponding Continuum TTL (`cost`) replay. Positive values favor the challenger. Compute each gain within a seed, matched by ordered workload, device, concurrency, cache capacity and series. Average those three gains. Report individual replays and sample SD. The seed samples can overlap.
- Compare 16 → 24 agents first at a fixed 50,912 tokens, then on the proportional diagonal. Compare both budgets at 24 to see how additional cache affects the result. The 16-agent, 76,384-token control tests for a concurrency × cache interaction on L4, A100 and v6e. Use the same-table B=0 control to isolate the batch estimate from other cost-model differences.
- Demand relative to KV capacity (`pressure_mean`) includes paused or evicted sessions. `kv_usage` averages physical usage over nonempty steps. `queued` averages waiting requests before those steps. `return_B` measures running requests immediately before a returning request enters the scheduler. `decode_B` counts one-token decode requests per nonempty step. `full_fraction` tracks the fraction of replay wall time until the active session count falls below the cap. Prefill-only steps contribute zero decodes. Sequences can queue even when clients are active.

## Frozen design

| Series | Session count per trace | Concurrent clients | KV tokens |
|---|---|---|---|
| Core, all four | 48 | 8 | 50,912 |
| Core, L4, A100 and v6e | 48 | 12, 16, 24 | 38,176, 50,912, 76,384 |
| Core, v5e | 48 | 12, 16, 24 | 38,176, 50,912 |
| Extended, A100 and v6e | 144 SWE-bench and Codex, 93 GAIA | 16, 32, 48 | 50,912, 101,824, 152,736 |

Each row crosses all listed client counts with all listed capacities. The core has 37 device settings and the extension has 18. Three benchmarks, three seeds and eight policies give 2,664 core plus 1,296 extended simulations. Each series has its own anchor. Eight agents at the historical ratio would have 25,472 tokens, below the 32,768-token context window. The proportional series starts at 12. The v5e fixed-cache 24-agent test is a stress test. All budgets are simulation scenarios pending capacity checks on the actual 32K servers.

Use the hardware-study cold prefill curves for `cost`. `dist`, `ema`, `bnow` and `paper_ttl` use matching device tables with a histogram, exponential moving average, current running count or B=0 respectively. Half-life is 20. `cost_release` is Lazy Release with κ=2 and the archived device rate. `pins_first` is the separate release-before-preemption ablation with cold-profile TTL. `baseline` is LRU. Full-input admission, 32-token blocks, 2,048 tokens per step, 256 sequences, Qwen3-4B, automatic KV dtype, SHA-256 prefix hashing and the same warm tool history are fixed. Use TraceLab gap resampling capped at 60 s for every workload, including Codex. This design differs from the older Codex replay with native gaps.

Use at least five complete turns per session. At 32K, 614 SWE-bench sessions qualify. Exclude the 48 IDs from the matched 16K calibration samples, leaving 566. The three 144-session SWE-bench sets are disjoint. Codex has 190 eligible sessions with disjoint 48-session cores and overlapping larger sets. GAIA has 93 sessions, so its core subsets overlap and all extended runs use the same pool with different orders and gap draws. Workload seeds are 0, 2 and 3. Hardware should replay the exact ordered inputs, gap draws and token lengths for the chosen seed. The sorted workload hash checks metadata and the input ID list checks order.

## Before timing hardware

The timing fits and cold prefill profiles come from the earlier matched study. The longest measured cold prefill was 16,128 tokens. Extending tables to 32K and B=24 or B=48 extrapolates these fits. The simulator uses the synchronous scheduler and a fitted clock. Hardware uses asynchronous scheduling. Do not treat simulations as hardware measurements. Check mixed prefill and decode shapes, measured throughput, actual allocated KV blocks and return batches on separate hardware calibration inputs. Compare against predictions before interpreting policy differences. Use separate 32K baselines even when the KV block count matches the 16K study.

First validate `cost`, `dist`, `cost_release` and `paper_ttl` on matched 16- and 24-agent inputs. Verify a clean baseline twice, compare deterministic token probes for each policy, and check request counts and counters after each replay. Preserve model revision, gap model, full-input admission, warm history and per-device execution settings. Do not extrapolate capacity from a different KV dtype. Use isolated benchmark servers and rotate policy order. Reserve three repeats for preselected comparisons.

Compare measured pressure for each workload and device against its own 32K anchor. Also compare with the historical 16K SWE-bench targets of 2.918× on L4, 2.863× on v5e, 2.760× on A100 and 2.720× on v6e. Treat ±10% as a diagnostic. For a secondary comparison, use only the seed 0 `cost` results to select the closest tested pressure to the historical target at each concurrency. Freeze that budget across policies, assess transfer on seeds 2 and 3, and retain all fixed-budget and proportional results. Label out-of-band or infeasible combinations explicitly. No policy-specific budget tuning.

## Run locally

Use the team's CPU vLLM environment with the patched scheduler and full input admission. Supply absolute paths for TOP (this repository), VLLM (patched fork), MODEL (local Qwen3-4B configuration), TRACES (private sessions.jsonl.gz and codex.jsonl.gz), OUT (new private working directory) and SHOW (reports). The scripts do not download or publish traces.

```bash
set -eu
umask 077
export TOP VLLM MODEL TRACES OUT SHOW
export PYTHONPATH="$VLLM:$TOP/bench/scripts:$TOP/bench/scripts/sim"
export VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_LOGGING_LEVEL=ERROR
mkdir -p "$OUT" "$SHOW"
python "$TOP/bench/tests/test_scaling.py"
python "$TOP/bench/scripts/sim/scaling.py" prepare
python "$TOP/bench/scripts/sim/scaling_report.py" &
python "$TOP/bench/scripts/sim/scaling_pressure.py" &
for i in 1 2 3 4 5; do
  python -u "$TOP/bench/scripts/sim/scaling.py" worker > "$OUT/w$i.log" 2>&1 &
done
wait
```

Jobs progress in phases. An exception writes a failure record and stops further claims. Touch `$OUT/STOP` for a graceful pause. To resume, first verify the previous workers have exited, investigate any failures and stale busy locks, archive stale records, clear the stop marker and restart workers and the reporter without running prepare. A code or model change requires a fresh campaign. Completed rows live in `$OUT/ok`. Full request records, processed token IDs and trace references should remain private. No results from startup checks enter the study.
