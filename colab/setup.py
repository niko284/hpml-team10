"""Install the experiment in a separate venv without changing Colab's torch."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
VENV = WORK / "venv"
PY = VENV / "bin/python"
WHEEL = "vllm-0.33.0rc1.dev430+g7b77ed581-cp38-abi3-manylinux_2_28_x86_64.whl"
URL = (
    "https://wheels.vllm.ai/7b77ed581d92fa14e34ab43344837bb1ca1b4257/"
    + WHEEL.replace("+", "%2B")
)
SHA = "0bc60623d3d0afda54cb4efdc5ca4cc9b2da5af79ec72381a5ff004f9b7cab9c"
MODEL = "1cfa9a7208912126459214e8b04321603b3df60c"


def check_engine(site):
    sources = json.loads((ROOT / "engine_blobs.json").read_bytes())
    for name, expected in sources.items():
        blob = (site / name).read_bytes()
        actual = hashlib.sha1(
            b"blob " + str(len(blob)).encode() + b"\x00" + blob
        ).hexdigest()
        if actual != expected:
            raise ValueError(f"Wrong serving source: {name}")
    print(f"Verified {len(sources)} vLLM Python files against the hardware build.")


def call(*cmd):
    subprocess.run(list(map(str, cmd)), check=True, cwd=WORK)


def main():
    wheel = WORK / WHEEL
    if not PY.exists():
        if shutil.disk_usage(WORK).free < 28 * 1024**3:
            raise RuntimeError("Free at least 28 GiB on the runtime disk.")
        if not shutil.which("uv"):
            call(sys.executable, "-m", "pip", "install", "-q", "uv")
        call("uv", "venv", "--python", "3.12", VENV)
    if (
        not (VENV / "installed").exists()
        or (VENV / "installed").read_text()
        != hashlib.sha256((ROOT / "constraints.txt").read_bytes()).hexdigest() + SHA
    ):
        if not wheel.is_file() or hashlib.sha256(wheel.read_bytes()).hexdigest() != SHA:
            call("curl", "-fSL", "--retry", "4", URL, "-o", wheel)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != SHA:
            raise ValueError("vLLM wheel hash mismatch")
        call(
            "uv",
            "pip",
            "install",
            "--python",
            PY,
            wheel,
            "-c",
            ROOT / "constraints.txt",
            "requests",
            "numpy",
            "aiohttp",
            "torch==2.14.0",
        )
        (VENV / "installed").write_text(
            hashlib.sha256((ROOT / "constraints.txt").read_bytes()).hexdigest() + SHA
        )
    site = Path(
        subprocess.check_output(
            [PY, "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
            text=True,
        ).strip()
    )
    for p in (ROOT / "overlay").rglob("*.py"):
        dest = site / p.relative_to(ROOT / "overlay")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    shutil.copyfile(ROOT / "measure/core.py", site / "vllm/v1/engine/core.py")
    check_engine(site)
    call(
        PY,
        "-c",
        """import torch, vllm, vllm._C_stable_libtorch, vllm._moe_C_stable_libtorch
from vllm.v1.core import estimate_with_func
from vllm.config import SchedulerConfig
assert SchedulerConfig.scheduler_reserve_full_isl is True
assert vllm.__version__=='0.33.0rc1.dev430+g7b77ed581', vllm.__version__
assert torch.__version__=='2.14.0+cu130', torch.__version__
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0), 'Select an A100 runtime'
print('vLLM', vllm.__version__, 'torch',torch.__version__, torch.cuda.get_device_name(0))""",
    )
    call(
        PY,
        "-c",
        """from huggingface_hub import snapshot_download
from pathlib import Path
import sys
p=Path(snapshot_download('Qwen/Qwen3-4B',revision=sys.argv[1],allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'],max_workers=3))
assert p.name==sys.argv[1] and list(p.glob('*.safetensors'))
Path('model_path').write_text(str(p))""",
        MODEL,
    )
    print("Model and server are ready.", flush=True)


if __name__ == "__main__":
    main()
