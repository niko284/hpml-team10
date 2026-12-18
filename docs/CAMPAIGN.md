# Unified campaign

This page describes the original rerun inventory. The [current dashboard](../results/dashboard/) also includes the later [A100 hardware extension](../results/matched/a100/README.md), [Codex study](../results/a100_codex/README.md) and [scaling simulations](SCALING32.md). The scope counts below refer to the earlier inventory.

[Results index](../results/rerun_status.csv) · [Original arguments](../configs/original_runs.json) · [Inventory](rerun_inventory.csv) · [Validation fixtures](../results/validation)

The source ID is the full SHA-256 of the historical summary. Its first 16 characters name the rerun directory. The index covers 123 hardware and 1,440 simulated configurations. The inventory also records 96 duplicate references. Rows marked outstanding include work still in progress. Never infer completion from a server log or a provisioned VM.

The active scope covers 123 hardware runs and 884 simulations. The 556 A100 simulations remain out of scope. See the [matched comparison](MATCHED.md) for the separate three-repetition design and its overlap with this inventory.

## A100 hardware

Zoe contributed 11 archived runs from `zoe-a100` at `64ff146`. These used a Colab A100-SXM4-40GB with a Python virtual environment and batch-invariant mode disabled. The two calibration and four validation replays used the step-log build. The five full-memory Codex replays used the standard build. The eight-policy matched comparison uses L4, TPU v5e and TPU v6e.

| Archive | Contents |
|---|---|
| [zoea100cv12132212](../results/campaigns/zoea100cv12132212/a100) | Two calibration and four validation runs |
| [zoea100cx12140112](../results/campaigns/zoea100cx12140112/a100) | Four Codex runs |
| [zoea100cx12140341](../results/campaigns/zoea100cx12140341/a100) | Codex `paper_ttl` with the b256 cost table clipped at zero |

The catalog checks the archived completion records, workload hashes, device and summary counts. The A100 raw paths in the inventory come from the runner configuration. No objects were found under those prefixes in the team bucket at integration time, so the per-request audit could not be independently repeated.

## Serving and workload provenance

| Component | Reproduction input |
|---|---|
| Serving engine | Upstream `7b77ed581` with [team10.patch](../patches/team10.patch), built as `3f1bb0be1df12b821f086cd89e34bddd1382301a` |
| Calibration instrumentation | [step_log.patch](../patches/step_log.patch) adds step recording to the same scheduler with `STEP_LOG_BUILD=1`. Only `serve --steps` records events. |
| Images | [infra/common.sh](../infra/common.sh) pins both v0.33.0 images by digest. The TPU image supplies TPU-Inference. The CUDA image uses matching prebuilt vLLM kernels. |
| Original policy inputs | [L4 profile](../results/runs/profile_nvidia-l4/prefill_profile.json), [TPU profile](../results/runs/profile_v5litepod-1/prefill_profile.json), [tool histories](../bench/data/tool_history) |
| Client | [replay.py](../bench/scripts/replay.py), [workload checks](../results/validation/inputs.json), [TraceLab gaps](../bench/data/gap_models/tracelab_claude_v0.0.1.json) |
| Method | [Run plan and exceptions](RERUN_PLAN.md) |

Each run records its project commit, server arguments, engine and image in `run_info.json`. The project commit changes as the runner and audit code evolve. Compare the engine revisions separately. Check out the recorded commit in a separate worktree to inspect exactly the shipped client. The corresponding archives are stored in the team's private GCS bucket. The original team contributions are integrated from hpml-team10, the Team 10 vLLM port and continuum_gpu at a7e4e8e.

| Prefix | Scope |
|---|---|
| `unidab71a` | 48 standard v5e jobs, four workers |
| `calf076a` | Two v5e calibration and six held-out jobs. The 32k TPU-Inference settings use 16-token blocks and a 64-sequence limit after a failed 256-sequence smoke test. |
| `ivaffab`, `uni009df`, `rr200bc`, `rs200bb` | 30 original L4 jobs across four worker archives |
| `prof0f5a_v5litepod-1` | Newly measured prefill profile. The exact replays retain their historical policy inputs. |
| `bucket0e7es0`, `bucket0e7es1` | Separate request-bucket probes. The 256 request slots require a different block size, 64 tokens. Keep these outside the calibration fit. |

The initial bucket attempts under bucket0f5a were excluded. The corrected client opens a new connection per request and allows the largest trial of 130 requests. Both seeds ran 575 trials, including observed 130-way decode steps. The prefill profile had 63 cold and 31 warm points. The production calibration used the two synchronous 32k replays alone. [Calibration sources](../results/calibration/v5e/sources.json) records all eight IDs. [Validation output](../results/calibration/v5e/validation.json) covers the other six, including all 5,427 request pairs.

## Audit and retrieve

Compact metadata are tracked under `results/campaigns`. Raw hardware logs live under the GCS prefix in each index row. The ignored local copy lives in `results/raw`. Access requires a team cloud account. For example, retrieve and independently audit the standard v5e group from the repository root.

```bash
mkdir -p results/raw/unidab71a
gcloud storage rsync --recursive gs://hpml-team10/results/runs/unidab71a results/raw/unidab71a
python bench/scripts/audit_campaign.py v5e results/raw/unidab71a --archive results/campaigns \
  --suite pilot pilot_load v5e_cost_trace v5e_cost_tracelab v5e_noise_r1 v5e_noise_r2 \
  v5e_noise_r3 v5e_final_r1_B v5e_final_r2_B v5e_final_r3_B
python bench/scripts/catalog.py
```

The checks cover per-session turn order, raw counts, errors, trace hashes and the source mapping. Missing first-token times are reported separately. The catalog is regenerated from audited metadata. It rejects a duplicate source ID. A simulator row requires its own validation marker. Neither fixture measurements nor historical summary files count as fresh runs.

## Simulator

Use Linux with the patched CPU vLLM source on PYTHONPATH, the Qwen3-4B model config and tokenizer locally, and the two verified compressed trace files. The validation command requires both calibration logs and all six held-out results. Set TRACES, MODEL and FIT to absolute paths. Use a fresh FIT directory. The wrapper checks trace IDs, counts and workload parameters before producing the cost tables.

```bash
python bench/scripts/sim/calibrate_v5e.py --root results/raw/calf076a/v5e \
  --trace "$TRACES/sessions.jsonl.gz" --model "$MODEL" --out "$FIT"
WORKERS=4 bash bench/run_sim.sh tpu_v5e "$TRACES" "$FIT" results/simulations "$MODEL"
python bench/scripts/catalog.py
```

The simulated pressure points keep the original block counts. Their 64-sequence limit follows the new calibration. The historical table named nopad uses 16-token spacing and unpadded request counts. GPU substitutes require their own calibration and explicit device labels. A missing accelerator cannot supply a new timing model.

## L4 substitutions

The short workload archives are `pilbe` and `pfixe`. The 32k runs are distributed across `cg92ca`, `cgs2a`, `crea` and `lastcalj`. The inventory gives the exact storage path for each run. The step-logging build uses the same serving code for calibration and held-out jobs, with step logging enabled only for calibration.

The initial L4 fit used both seed-1 inputs and nine available seed-0 validation runs. To reproduce an interim check, assemble only the IDs in the corresponding `sources.json` and pass `--allow-partial-validation` to `calibrate_l4.py`. The flag requires both training runs and at least one held-out run. It lists the missing validation cases explicitly. The full check below requires all 12 held-out cases. The simulation grid uses the fitted timing model and retains the original 5,800 tokens/s fallback for cost-aware release when a workload omitted that parameter.

For an interrupted standard L4 campaign, pass a fresh name and the remaining 16-character source IDs to `bash bench/run_l4.sh`. With no IDs the runner schedules the entire original L4 group. The repeated baseline gate applies to every VM.

The former RTX 5080 workloads have separate suite names. Use `--suite calib exp1` on an L4 built with step logging and `--suite pilot test_continuum test_experiment test_gapmodel` for the other 12 jobs. The calibration and validation configuration uses synchronous scheduling, 32-token blocks, a 2,048-token step budget, 256 sequence slots and FP8 KV. The L4 calibration reads CUDA graph sizes directly from each server log. Run the following commands only after checking all 14 calibration and held-out runs. L4_DIR must contain the downloaded calib and exp1 folders.

To assemble the 14 runs across workers, use a fresh L4_DIR. From the repository root, download only the audited directories selected by the catalog. The raw paths can refer to either team bucket. A failed transfer stops the download.

```bash
export L4_DIR
python - <<'PY'
import csv, subprocess, os
from pathlib import Path

with open("results/rerun_status.csv", newline="") as stream:
    rows = [r for r in csv.DictReader(stream)
            if r["execution"] == "hardware" and r["device"] == "nvidia-l4"
            and r["suite"] in {"calib", "exp1"} and r["status"] == "verified"]
if len(rows) != 14 or len({r["source"] for r in rows}) != 14:
    raise SystemExit("Expected 14 distinct audited L4 inputs")
for row in rows:
    dest = Path(os.environ["L4_DIR"]) / row["suite"] / row["source"][:16]
    dest.mkdir(parents=True, exist_ok=False)
    subprocess.run(["gcloud", "storage", "rsync", "--recursive", row["raw"], str(dest)], check=True)
PY
python bench/scripts/sim/calibrate_l4.py --root "$L4_DIR" \
  --trace "$TRACES/sessions.jsonl.gz" --model "$MODEL" --out "$L4_FIT"
WORKERS=4 bash bench/run_sim.sh l4 "$TRACES" "$L4_FIT" results/simulations "$MODEL"
```

These simulations use the original RTX workload grid with the L4 timing model. Report them as L4 simulations. Use the indexed project commit to reproduce a completed simulation group because the resume check includes the source files and command line.
