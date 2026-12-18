# Eight-policy hardware study

The [four-device dashboard](../results/dashboard/) combines the original 72 cloud replays documented below with [24 A100 replays](../results/matched/a100/README.md). Run the [quickstart](../README.md#66-quickstart-headline-result) for the complete 96-run check. The later [16K validation](../results/dashboard/validation16.csv) compares the fitted simulator with these measurements.

[Download individual measurements](../results/matched/measurements.csv). Each row represents one audited replay. Times are in seconds and cache hit rate is a fraction. The summary column links the row to its original JSON file. The audit script regenerates this table.

[Live index](../results/matched/index.csv) · [Evidence](../results/matched/index.json) · [Original inventory](../results/rerun_status.csv)

The original cloud design has three devices, eight policies and three repetitions of one workload. Every repetition uses the same input sessions and the same gap draws. Report the number of repetitions available for each cell. The three runs address execution variability on those inputs. They do not represent independent workload samples.

The 72 slots include matching runs from the original inventory. Count each physical run once. The original v5e noise groups supply baseline, fixed TTL and Continuum TTL for all three repetitions. The first L4 Continuum TTL slot uses the batch-invariant TraceLab replay d8c0797f69f7fdee. Earlier L4 controls using default kernels stay in the original inventory. All new L4 jobs require batch-invariant mode. Index entries contain the source ID, project commit, engine, image, raw path and summary path. This study runs the standard serving build. The two baseline-only calibration inputs per device use the step-log build with synchronous scheduling to isolate forward times.

## Workload

Run Qwen3-4B with a maximum length of 16,384 tokens and 1,591 blocks of 32 tokens. Use SWE-bench with 16 concurrent agents, 48 sessions, 536 turns and the TraceLab gap model capped at 60 seconds. Session and gap seeds are both zero. Check the canonical workload digest across all jobs. It covers session ID, turn, prompt length, output length, tool and gap. The catalog also checks trace content, cache capacity, effective serving configuration, scheduler decisions, pin balance, raw requests and session totals.

## Policies

- Baseline uses the normal request queue and prefix caching.
- Continuum uses static 2-second TTL and job priority.
- Cost uses the original device prefill profile and the Team 10 dynamic TTL.
- Always-hold leaves pins without a fixed expiration.
- B-now, EMA and distribution use the same table of estimated reload cost against length and concurrent decodes. The estimators use current running count, rounded decayed mean, and expected cost under a decayed histogram. The half-life is 20 observations.
- Cost-aware release uses kappa 2 from the historical hardware setting. It estimates device prefill throughput as 4,096 divided by the fitted zero-decoder reload cost at that length. This is distinct from the original before-preemption ablation.

Use the same warm TraceLab history for each Continuum variant. Check each new VM against two independent baselines and match the six greedy token sequences under each policy before timing that policy. Reused controls use their original device validation records. L4 and v5e shared a first-round gate. Both devices had to complete all eight policies before rounds two and three. The v6e extension used a separate gate. Rotate the policy order across rounds. Controls were acquired on earlier workers, so the design is not fully randomized across worker lifetimes.

## Run and audit

### TPU v6e measurements

All 24 timed replays used v6e-1. The first round used `sixctrlnl`, `sixb` and `sixc`. Workers `sixd` and `sixe` split the policies for rounds two and three. The [measurements](../results/matched/measurements.csv) cover 12,864 completed v6e requests. These runs used the [v6e calibration](../results/matched/calibration/v6e) for policy costs. They did not validate a v6e simulator.

Use `v6e` as the matched target and `v6e-1` as the cloud accelerator. The v6e extension has its own first-round gate. It requires eight verified policies before either later repetition. Each measurement uses the original 16K workload and the same 50,912-token cache limit. A dry run lists the outstanding slots.

```bash
python bench/scripts/matched.py v6e --rounds 1
```

Run `PROFILE_RUN="$fresh" bash bench/profile.sh` on the standard build and the two calibration replays below on the step-logging build. After fitting, archive the standard build's checked prefill profile at `results/matched/calibration/v6e/prefill_profile.json`. Stage the same file as `profiles/v6e-1.json` in the worker bucket. The cost policy checks its digest before replay. Use a separate prefix for every worker. For four workers, one possible partition is `baseline always_hold`, `continuum cost`, `bnow ema` and `dist cost_release`.

### Shared procedure

Use the pinned build and deployment instructions in [RERUN_PLAN.md](RERUN_PLAN.md). Set the device to v5e, v6e or l4. On L4 also set VLLM_BATCH_INVARIANT=1. Each execution uses a fresh prefix. Perform the device probes on the chosen build. For calibration, provision with STEP_LOG_BUILD=1 and run the following on the VM.

```bash
source /etc/team10.env
export ACCELERATOR
python3 bench/scripts/matched.py "$device" --calibrate "$prefix"
```

Calibration uses disjoint sets of 24 SWE-bench sessions selected with seeds 1 and 32, concurrency 6 and 16, output cap 128, gap scale 0.05. The output cap and compressed gaps apply only to the calibration. Download the entire prefix to results/raw and retain the original unidab71a control to check session overlap. On the host, fit from the two step logs with NumPy. Commit the resulting device directory before shipping a worker.

```bash
python bench/scripts/matched_fit.py "$device" "results/raw/$prefix"
python bench/scripts/matched.py "$device" --rounds 1
```

The table covers lengths 128 to 16,384 by 128 and concurrent decode counts 0 through 16. It uses the project's 2,048-token step model with an 8,192-token reference decoder context. This is a modeled policy input. Only replays on the actual accelerator enter this study as measured jobs.

On an ordinary serving build with the same environment setup, pass --execute and a fresh name. The runner reads the committed index. Assign distinct subsets with --policies for parallel workers. Never launch overlapping subsets against a stale index.

```bash
python3 bench/scripts/matched.py "$device" --rounds 1 --execute "$fresh"
```

Download results/runs/$fresh from the configured bucket into results/raw/$fresh. Keep original controls in results/raw as well. Run the local audit and commit the updated index before launching later rounds with --rounds 2 3. A failed worker can contribute its completed, independently validated rows. The next worker should use a new prefix.

```bash
python bench/scripts/matched_audit.py "$fresh"
```
