"""Write runs/<run>/server_info.json describing the hardware and software a
server run used. Called by serve.sh once the server is ready.

Usage: python -I scripts/server_info.py --log logs/<run>.log --out runs/<run>/server_info.json \
           --model Qwen/Qwen3-4B -- <vllm serve args...>
"""

import argparse
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("serve_args", nargs="*")
    args = ap.parse_args()

    gpus = []
    q = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version,pci.bus_id,compute_cap",
           "--format=csv,noheader")
    for line in (q or "").splitlines():
        name, mem, drv, bus, cc = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "memory_total": mem, "driver": drv, "pci_bus": bus,
                     "compute_capability": cc})
    cuda_driver = re.search(r"CUDA Version: ([\d.]+)", sh("nvidia-smi") or "")

    fork = os.path.join(ROOT, "vllm-continuum")
    diff = sh("git", "-C", fork, "diff") or ""
    import torch  # noqa: E402 - only needed here
    import vllm   # noqa: E402

    snap = glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--{args.model.replace('/', '--')}/snapshots/*"))
    log = open(args.log).read()
    grab = lambda pat: (m.group(1) if (m := re.search(pat, log)) else None)  # noqa: E731

    info = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(), "os": platform.platform(),
        "cpu": grab_cpu(), "cpu_count": os.cpu_count(), "ram_gb": ram_gb(),
        "gpus": gpus, "cuda_driver_api": cuda_driver.group(1) if cuda_driver else None,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "vllm": vllm.__version__,
        "vllm_continuum_commit": sh("git", "-C", fork, "rev-parse", "HEAD"),
        "vllm_continuum_patch_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "vllm_continuum_patched_files": (sh("git", "-C", fork, "diff", "--name-only") or "").split(),
        "model": args.model,
        "model_snapshot": [os.path.basename(p) for p in snap],
        "serve_args": args.serve_args,
        "measured": {
            "model_weights_gib": grab(r"Model loading took ([\d.]+) GiB"),
            "kv_cache_memory_gib": grab(r"Available KV cache memory: ([\d.]+) GiB"),
            "kv_cache_tokens": grab(r"GPU KV cache size: ([\d,]+) tokens"),
            "attention_backend": grab(r"Using (\S+(?: \S+)?) backend"),
        },
    }
    if info["measured"]["kv_cache_tokens"]:
        info["measured"]["kv_cache_tokens"] = int(info["measured"]["kv_cache_tokens"].replace(",", ""))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(info, open(args.out, "w"), indent=2)


def grab_cpu():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None


def ram_gb():
    try:
        kb = int(re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read()).group(1))
        return round(kb / 2**20, 1)
    except (OSError, AttributeError):
        return None


if __name__ == "__main__":
    main()
