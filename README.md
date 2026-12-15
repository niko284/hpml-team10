# HPML Team 10: hardware-aware KV-cache retention for agents (GPU vs. TPU)

## Verified results

| Data | Coverage |
|---|---|
| [Matched hardware measurements](results/matched/measurements.csv) | Eight policies on L4, TPU v5e and TPU v6e, three repetitions each. [Workload and control reuse](docs/MATCHED.md) |
| [Rerun inventory](results/rerun_status.csv) | One row per original configuration. Filter by `status` to separate verified, outstanding and excluded rows. The device column identifies L4 substitutions. |
| [TPU validation](results/calibration/v5e/validation.json) | Six held-out hardware runs. [Fit inputs](results/calibration/v5e/sources.json) |
| [L4 validation](results/calibration/l4/validation.json) | Twelve held-out hardware runs with 16,986 paired requests. [Fit inputs and validation coverage](results/calibration/l4/sources.json) |

The inventory covers 123 hardware runs and 884 simulations, including [11 A100 hardware runs from Zoe](docs/CAMPAIGN.md#a100-hardware). Ten rows of the matched comparison also appear in the inventory, giving 185 distinct hardware runs across the two tables. Separate probes and the matched study's calibration workloads are outside this count. The former RTX 5080 workloads use L4 hardware and L4 simulation timings. The 556 A100 simulations remain out of scope.

## Repository layout

One repository for both platforms. The same vLLM fork, scheduler, trace and replay client run on a
Google Cloud GPU VM and a TPU VM; only the model execution layer underneath differs.

| Path | |
|---|---|
| `infra/` | create / use / delete VMs (`up.sh`, `ssh.sh`, `sync.sh`, `status.sh`, `down.sh`) and the scripts installed on them (`serve`, `save`, `fetch-src`) |
| `bench/` | trace preparation, replay client, sweeps, results log, data provenance (imported from continuum_gpu with its history) |
| `docker/` | notes on the base images |

The [unified campaign](docs/CAMPAIGN.md) uses upstream vLLM `7b77ed581` with
[Team 10's scheduler](patches/team10.patch). Both FCFS and Continuum use this build.
The [results index](results/rerun_status.csv) links each original configuration to its verified
rerun, including the device and exact code revisions. Historical runs remain in `results/runs`.

## Machines

`infra/up.sh <profile> [max-run-duration, default 4h]`; the VM deletes itself when the duration ends.

| Profile | Device | Machine | Image |
|---|---|---|---|
| `v5e` | TPU v5e-1 (16 GB) | flex-start queued resource, us-west4-a | `vllm/vllm-tpu:v0.33.0` |
| `v6e` | TPU v6e-1 (32 GB) | flex-start queued resource, us-east5-a | `vllm/vllm-tpu:v0.33.0` |
| `l4` | NVIDIA L4 (24 GB) | `g2-standard-8`, us-west4-a | `vllm/vllm-openai:v0.33.0` + fork |
| `a100` | NVIDIA A100 (40 GB) | `a2-highgpu-1g`, us-west4-b | `vllm/vllm-openai:v0.33.0` + fork |

VMs have internal IPs only, so each region needs Cloud NAT (and, for TPUs, Private Google Access on
the `default` subnet). `up.sh l4` tries 13 L4 zones and skips regions without NAT. To add a region:

```bash
R=us-central1   # example
gcloud compute routers create team10-router-$R --network=default --region=$R --project hpml-project-514602
gcloud compute routers nats create team10-nat --router=team10-router-$R --region=$R \
  --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges --project hpml-project-514602
```

How the fork gets onto each platform:
- **TPU:** vLLM in the image is pure Python, installed editable at `/workspace/vllm`. `serve --dev`
  mounts the fork over it.
- **GPU:** vLLM ships compiled CUDA kernels next to its Python code, so the fork is installed into a
  local image `team10/vllm-gpu`, editable, with `7b77ed5`'s prebuilt kernels
  (`VLLM_USE_PRECOMPILED=1`). `v0.33.0` and `7b77ed5` pin the same torch and CUDA libraries.
  `serve --dev` runs that image.

## How code reaches a VM

`up.sh` uploads archives of this repository's HEAD and the reproducibly patched vLLM revision to
`gs://hpml-team10/src/<name>/<sha>.tar.gz`. The VM installs both under `/data/src` on boot.
The startup scripts are sent separately as VM metadata. Use a clean checkout for reproduction.
The build reads upstream Git objects from `../vllm` unless `VLLM_SRC` is set.

```bash
git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git ../vllm
source infra/common.sh
unified_revision
```

## Workflow

```bash
infra/up.sh v6e                      # or l4 / a100 / v5e
infra/ssh.sh <you>-v6e               # setup is done when /data/ready exists

# on the VM
cd /data/src/hpml-team10
bench/prepare_traces.sh              # once per bucket: builds /data/traces/qwen3/sessions.jsonl.gz
serve --dev --run smoke Qwen3-4B --max-model-len 16384 --scheduling-policy continuum
sudo docker exec vllm python3 /data/src/hpml-team10/bench/scripts/smoke_test.py   # another shell
serve stop                           # graceful: writes Continuum's scheduler_timestamps
bench/sweep.sh pilot "2 4 6" --num-sessions 16 --max-context 16384
bench/profile.sh                     # recompute-cost curve (Prefill-Reload) on an idle server
save                                 # uploads /data/results, /data/traces, the TPU compile cache

# locally
infra/down.sh
```

Each server run gets `/data/results/runs/<name>/` (uploaded by `save` to `gs://hpml-team10/results`):

| File | Contents |
|---|---|
| `run_info.json` | device, accelerator / GPU, image and digest, fork / base / repo commits, serve args |
| `cache_config_info.txt` | the cache config the server chose (block size, number of KV blocks, ...) |
| `server.log` | full server log (written by `serve stop`) |
| `scheduler_timestamps` | per-agent arrival / pin / unpin / eviction timeline (on graceful stop) |
| `replay/summary.json` | replay metrics plus manifest (trace sha256, gap model, block size, repo commit) |
| `replay/{requests,sessions}.jsonl` | per-request / per-session raw data |

## Keeping GPU and TPU comparable

Both run the same scheduler code (`vllm/v1/core/sched/scheduler.py` from the fork); only memory size
and step timing should differ. Things that can still differ and should be pinned or recorded:
- **Block size.** TPU picks its attention kernel's page size unless `--block-size` is given; GPU uses
  16. Prefix-cache hits are counted in whole blocks. `replay.py` reads the server's block size for its
  oracle; `cache_config_info.txt` records it.
- **Batching settings.** Pass the same `--max-num-seqs`, `--max-num-batched-tokens` and async
  scheduling setting on both.
- **tpu-inference "continue decode"** (`--additional-config '{"enable_continue_decode": true}'`)
  patches the scheduler to reserve extra KV blocks on TPU only. Leave it off.

## Not yet verified (no VM has run this setup yet)

- GPU quota for A100 / L4 in the project, and that the GPU zones are in a region with Cloud NAT
  (VMs have internal IPs only). Check with
  `gcloud compute regions describe us-west4 --project hpml-project-514602 | grep -B1 -A1 -E "A100|L4"`
  and `gcloud compute routers list --project hpml-project-514602`.
- The GPU OS image family `ubuntu-accelerator-2404-amd64-with-nvidia-580`
  (`gcloud compute images list --project ubuntu-os-accelerator-images --filter="family~nvidia"`).
- That SIGINT stops vLLM gracefully in the container, so `scheduler_timestamps` is written.
- That `bench/prepare_traces.sh` reproduces the RTX 5080 pilot trace (`facf97c7…`): the images use
  transformers 5.x, the pilot used 4.56.2. If it differs, the new trace is the one to use for every
  run from now on.
