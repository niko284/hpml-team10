# Colab A100 replays

Open `HPML_A100.ipynb` (distributed as `HPML_A100_SWEbench.ipynb`) in Colab. Choose an A100 with a CUDA 13 compatible driver (580 or later). The notebook verifies the companion file `HPML_A100_inputs_v2.zip` before loading code. Put it in My Drive or select it when prompted. Keep that file private because it contains the pretokenized traces. No Cloud CLI credentials are needed.

The optional `codex` study completes the three missing Codex policies, one replay each. We follow [the original A100 simulation design](https://github.com/Edwardzzz-c/continuum_gpu/blob/a7e4e8e/docs/EXPERIMENT_A100_FULL_SIM.md) for the half-life of 10. The notebook fixes the cache at the 6,599 blocks recorded on Zoe's A100, uses the 256-decoder table with negative entries clipped to zero, and records the real device model. The five existing runs used automatic cache sizing. Compare these as additional observations and disclose the explicit cache cap. See [the existing measurement details](../docs/CAMPAIGN.md#a100-hardware).

The default `swebench` study runs the [matched study](../docs/MATCHED.md) on a fourth device. It uses the same 16-agent trace digest, calibration seeds, policy settings, and replay order as the original study. The new A100 table and profile come from the current device. SWE-bench enables GPU batch invariance as in the L4 campaign. Codex keeps it off as in the earlier A100 runs. Greedy token mismatches stop execution. No release-before-preemption variant is included.

## Resuming and collecting results

Version 2 uses a separate `a100-v2` output folder. The preflight checks compare the chosen configuration with the corresponding archived runs (72 SWE-bench and five Codex). The last cell writes `comparison_runs.csv` and `comparison_by_policy.csv` for the selected workload, with separate labels for new and archived measurements.

The notebook reuses the v2 archive and existing campaign. At the start of cell 4 it links the CUDA 13 runtime from `nvidia/cu13/lib/libcudart.so.13` to the `lib64/libcudart.so` name searched by FlashInfer. It verifies the linked runtime and driver and runs the FlashInfer sampler on the GPU before starting a server. The link stays inside the virtual environment.

Cell 2 extracts the input archive, installs the complete embedded copy of `a100.py` and verifies its SHA-256. When changing the runner, update the embedded copy and `RUNNER_SHA` in the notebook. The runner checks the scheduler startup line. If log evidence is missing, it checks the identity and resolved settings of the live vLLM server, including CUDA graph capture sizes during calibration. Conflicting settings stop execution. Each validated server saves `resolved_scheduler.json` alongside the log.

If cell 4 fails after vLLM writes a server log, the notebook prints the first error context and copies the latest `server.log` and available `run_info.json` to `diagnostics/<attempt>` in the study folder. These files are separate from checkpoints. Check the first engine error before retrying.

Only run one writer per campaign, device and study. Reuse the same input archive and campaign to resume. Each verified replay has an archive and a final marker with its SHA-256. Interrupted jobs restart from the beginning. The CSV contains one row per timed replay. Calibration inputs, logs, probes and timed results are saved in separate archives under My Drive / HPML Team 10. Select a different campaign name for an independent new study. No results are pushed to GitHub automatically.

## Rebuilding the input file

The notebook uses a Python 3.12 environment. The installer verifies the exact upstream wheel and overlays the Python files changed by the serving build. The optional step logger is active only for calibration. Dependency versions are in `constraints.txt`. The packer needs the original project Git objects, including the synthetic serving and step-log commits from [infra/common.sh](../infra/common.sh), and the two processed trace files. Use an output location outside Git.

```bash
python colab/pack.py --vllm ../vllm --continuum ../continuum_gpu \
  --sessions /path/to/sessions.jsonl.gz --codex /path/to/codex.jsonl.gz \
  --out ~/Downloads/HPML_A100_inputs_v2.zip
```

If the bundle changes, update the BUNDLE digest in the notebook before distributing the pair. A different bundle requires a new campaign. To check inputs offline, unzip into a scratch directory and run `python a100.py --study codex --plan` and `python a100.py --study swebench --plan` in an environment with aiohttp. Both checks include workload and token totals. The latter also checks that the calibration and measurement sessions are disjoint.
