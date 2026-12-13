# Team 10 full rerun plan

## December 13 campaign

Use the Team10 checkout for the entire campaign. The first four TPU workers use project dab71c240 with engine 3f1bb0be1. Their GCS root is `gs://hpml-team10/results/runs/unidab71a/v5e/`. Each worker claims 12 distinct source IDs. A worker claim, smoke test or replay summary alone does not establish completion. Count an ID after its completion marker and raw logs pass the audit. Keep failed attempts in separate prefixes.

The first TPU controls in [results/validation](../results/validation) cover static, cost, always_hold and cost_release against FCFS. The first L4 comparison in `checkfd267s_nvidia-l4` failed exact token equality. Independent baseline processes are part of the new L4 gate. If batch invariance is enabled, record it for every policy, including FCFS. Preserve original cost profiles for exact configuration replays. Fresh profile measurements need a distinct result path.

The legacy TPU calibration with 32k context, 16-token blocks and 256 maximum sequences failed before serving. The TPU kernel requested 2 MiB of shared memory on a 1 MiB limit. Use `CALIB_MAX_SEQS=64` or `128` with `bench/check_calibration.sh` to test smaller limits. Use `--tpu-max-seqs` only for a limit that passes the 16-token check. Record this as a configuration change. Keep the simulator, calibration and held-out measurements synchronous and use the same limits in all three.

Longer campaigns can be checked from the repository root in a Python environment with aiohttp installed.

```bash
python -m unittest discover -s bench/tests
mkdir -p /tmp/team10/unidab71a
gcloud storage rsync --recursive gs://hpml-team10/results/runs/unidab71a /tmp/team10/unidab71a
python bench/scripts/audit_campaign.py v5e /tmp/team10/unidab71a --archive results/campaigns \
  --suite pilot pilot_load v5e_cost_trace v5e_cost_tracelab v5e_noise_r1 v5e_noise_r2 \
  v5e_noise_r3 v5e_final_r1_B v5e_final_r2_B v5e_final_r3_B
```

The archive holds small metadata files grouped by campaign. Keep the raw logs under the corresponding GCS prefix. The L4 gate in [repeatdab71](../results/validation/repeatdab71_nvidia-l4.json) passed across two baselines and two policies. The [32k smoke test](../results/validation/cal64dab71b16_v5litepod-1.json) passed at 64 maximum sequences. All 77 replay requests joined to their engine steps. Use that setting for calf076a. GPU_FLEX_WAIT and GPU_ZONE select a bounded GPU queue window and one zone.

The audit exits nonzero for missing or inconsistent jobs. Review missing first-token times before using latency metrics. After an interrupted worker has stopped, use `--only` with the pending 16-character IDs and a fresh `--execute` name. Pass both campaign roots to the audit. It rejects duplicate completions. Keep accelerator substitutions labeled. L4 runs cannot supply A100 or RTX 5080 timing profiles.

Flex Start is the default TPU allocation with a provider-enforced lifetime. For other TPU allocations, `SPOT=1` or `TPU_STANDARD=1` uses a 20-minute default queue window and a guest deletion timer. TPU_QUEUE_WAIT changes only the provisioning window. Confirm the timer with `systemctl status team10-deadline.timer` and monitor queued resources externally. Restore any temporary subnet setting after the last worker using it is gone.

All new jobs use the Team10 scheduler on vLLM 7b77ed581. The same Python policy implementation runs on v5e, L4 and in the CPU simulator. Preserve both original result sets as historical references. The old 0.10.2 engine is outside this campaign.

## Coverage and time budget

[Inventory](rerun_inventory.csv) lists one row per tracked replay summary in hpml-team10 at c31b1e5 (results/runs) and continuum_gpu at a7e4e8e (runs). Revision identifies the inventory snapshot. Recover the original execution revision separately from run metadata. The inventory is a checklist, not an executable configuration.

| Suite | Jobs to rerun | Historical replay time |
|---|---:|---:|
| Team10 L4 | 30 | 10.4 h |
| Team10 v5e | 48 | 7.2 h |
| Continuum pilots, tests, calibration and exp1 | 26 | 12.0 h |
| Continuum v5e calibration and validation | 8 | 6.8 h |
| Continuum A100 calibration, validation and full-memory Codex | 11 | 7.5 h |
| CPU simulations | 1,440 | Estimate 8 CPU-hours at 20 s each. Time a pilot first. |

The 123 hardware replays took 43.95 device-hours in total. Allow extra time for provisioning, image builds, warmups, profiling, retries and uploads. Time one complete run per device before estimating cost. Check RTX 5080 access, TPU/GPU quotas, storage access and spend limits before scheduling. Use one active benchmark per device. Different devices can run concurrently.

All 96 sim_ttl0 summaries also appear byte-for-byte in sim_pressure. Rows marked alias point to the original path in notes. Run once and reference the fresh ID in both suites. Nine older bench/runs summaries are identical to continuum_gpu pilots/tests already covered. Preserve distinct repetitions even when their parameters match. All five A100 Codex summaries are present on the inspected main commit.

Track the following separately because they lack replay summaries.

- [ ] Regenerate both Team10 prefill profiles and the per-device simulator timing fits and cost tables.
- [ ] Repeat KV dtype quality and speed checks, TPU bucket probes for both seeds, and device smoke tests. Archive failed attempts and the aborted L4 run as history. Retry their intended configurations if still uncovered.
- [ ] Rebuild the workload gap and pin-rate analyses, simulator validation reports, plots and tables.
- [ ] Reconcile local inventory with GCS and teammates' untracked runs. Record any missing inputs or unavailable hardware explicitly. The planned four v6e jobs are new work.

## Reproducible build

Use Git Bash on Windows or bash on Linux. The build reads [the scheduler patch](../patches/team10.patch) from this checkout. It includes the Team10 port through 3df08b703 and the policies adapted from continuum_gpu a7e4e8e. The upstream git object database can be a clean upstream clone. No private fork branch or teammate checkout is required. The temporary Git index leaves the vLLM worktree, normal index and branch alone.

```bash
git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git ../vllm
source infra/common.sh
unified_revision
```

The default build resolves to 3f1bb0be1df12b821f086cd89e34bddd1382301a. The TPU image contains tpu-inference a14edd7a4af7d7597638da5bf36b4e440a203bba. Both v0.33.0 image digests are pinned in infra/common.sh. The GPU launches by build revision. The TPU uses the editable vLLM mount and the image's own TPU plugin. For calibration only, STEP_LOG_BUILD=1 adds synchronous engine instrumentation. Pair it with serve --steps. This instrumented build needs its own hardware check.

## Workload checks

The original arguments are stored by summary SHA-256 in [original_runs.json](../configs/original_runs.json). The two compressed trace files are staged under gs://hpml-team10/traces/qwen3. Their decompressed SHA-256 digests and the six historical shortfalls are in [inputs.json](../results/validation/inputs.json). The eight older summaries without hashes use the November pilot geometry in bench/RESULTS.md and the shared trace as a reconstruction. Count them separately. All RTX 5080 hardware jobs move to the L4 and carry changed-config labels. Keep all original hardware names on historical data.

```bash
python bench/scripts/check_inventory.py --sessions /data/traces/qwen3/sessions.jsonl.gz --codex /data/traces/qwen3/codex.jsonl.gz
python bench/scripts/campaign.py v5e --shards 4 --worker 0
python bench/scripts/campaign.py l4 --suite l4_final_r1_B l4_final_r2_B
python bench/scripts/sim/campaign.py tpu_v5e --traces /data/traces/qwen3 --calibration /data/profiles --output /data/results/sim
```

The two campaign commands default to planning. Assign each worker a unique zero-based index with identical suite and shard settings. Hardware workers run sequentially on each device. With four v5e workers the estimated historical replay times are 3.52, 3.53, 3.53 and 3.47 hours, excluding setup, compilation, validation and uploads. Plan for cold starts. Verify quota and capacity before any launch. One global GPU was available on December 13. Google denied requests for four global GPUs and one A100 in us-central1.

## Validation before measurement

- Run the three original Continuum test files and test_continuum_unified.py in the patched vLLM tree. Run scripts from this repo using the same scheduler source.
- Run bench/check_device.sh with a unique name on the provisioned VM. Compare each policy to its own device's baseline with bench/scripts/verify_probes.py. The probe covers three two-turn jobs with fixed greedy output lengths. The release probe uses a fixture throughput and exercises ordinary cache returns. It does not measure release under memory pressure.
- Check replay counts, the effective KV geometry, trace hashes, scheduler logs and clean shutdown. A missing server flag or changed cache geometry needs investigation. The original TPU backend used 16-token blocks. Verify that setting on TPU-Inference before accepting any 32k-context run.
- Hardware execution uses --execute followed by a fresh campaign name on the VM. Use a new name after an interrupted attempt to preserve prior logs. Configure STAGE_MODEL=Qwen3-4B, a bounded VM duration, unique VM_SUFFIX and AUTORUN_NAME, and AUTODELETE=1. SPOT=1 requests interruptible GPU capacity.
- Fit new timing models from calibration runs only. Confirm held-out measurements before using --execute on a simulated sweep. The older timing files may be used for smoke checks only. The historical RTX and A100 simulation profiles are distinct from L4 and must not be presented as L4 data.
- Archive original row IDs with each result. Exclude aliases, incomplete jobs and validation fixtures from reported aggregates. Report each accelerator, implementation revision, context, cache capacity, load and gap model.
