"""Launches a Halo training script from this checkout on Modal GPUs.

    modal run bro_webarena/modal_train.py::stage_qwen4      # once: download the Qwen4 release to the volume, no GPU
    modal run --detach bro_webarena/modal_train.py --config bro_webarena/configs/qwen4-35b-a3b-sft-smoke.yaml
    modal run --detach bro_webarena/modal_train.py::merge_qwen4_adapter --adapter runs/<run>/checkpoint-N --output merged/<name>

The Halo image carries its own copy of Halo at /workspace; this mounts the checkout at /checkout and runs from
there, so the checkout's Halo and `bro_webarena` are what trains. Model files and caches live on a Modal volume.
"""

import os
import subprocess
from pathlib import Path

import modal

REPOSITORY = Path(__file__).resolve().parent.parent
CHECKOUT = "/checkout"
DATA_ROOT = "/mnt/halo"
QWEN4_RELEASE = "Qwen/Qwen4-35B-A3B"
QWEN4_SNAPSHOT = f"{DATA_ROOT}/models/Qwen4-35B-A3B"
# On the container's own disk: its links into the volume are made again at each launch.
QWEN4_PREPARED = "/root/models/qwen4-35b-a3b-exp"

app = modal.App("bro-webarena-train")
volume = modal.Volume.from_name("bro-webarena-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": CHECKOUT,
            "HF_HOME": f"{DATA_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{DATA_ROOT}/hf/datasets",
            "TMPDIR": f"{DATA_ROOT}/tmp",
            "HALO_DATA_ROOT": DATA_ROOT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    .add_local_dir(REPOSITORY, CHECKOUT, ignore=[".git", "**/__pycache__", "checkpoints", ".env*"])
)


def _run(*command: str) -> None:
    subprocess.run(command, cwd=CHECKOUT, check=True)


@app.function(image=image, cpu=16, memory=32768, volumes={DATA_ROOT: volume}, timeout=4 * 3600)
def stage_qwen4() -> None:
    """Download the Qwen4 release to the volume, resuming a partial copy. Runs without a GPU: it is 113 GB."""
    _run("hf", "download", QWEN4_RELEASE, "--local-dir", QWEN4_SNAPSHOT, "--max-workers", "16")
    volume.commit()


@app.function(image=image, cpu=16, memory=65536, volumes={DATA_ROOT: volume}, timeout=4 * 3600)
def merge_qwen4_adapter(adapter: str, output: str) -> None:
    """Fold a LoRA adapter trained on the prepared Qwen4 checkpoint into it. Both paths are relative to the volume.

    The merged checkpoint keeps the `qwen4_exp` names, which Halo's rollout servers serve.
    """
    _run("python", "bro_webarena/qwen4_checkpoint.py", QWEN4_SNAPSHOT, QWEN4_PREPARED)
    _run(
        "python", "scripts/after_training/merge_peft_adapters.py", "--streaming",
        "--adapter_dir", f"{DATA_ROOT}/{adapter}", "--output_dir", f"{DATA_ROOT}/{output}",
    )  # fmt: skip
    volume.commit()


@app.function(image=image, gpu="B200:2", cpu=16, memory=196608, volumes={DATA_ROOT: volume}, timeout=2 * 3600)
def train(script: str, config: str, nproc: int, prepare_qwen4: bool) -> None:
    """Run `script` on `config` under torchrun; `prepare_qwen4` first relabels the staged Qwen4 release."""
    os.makedirs(f"{DATA_ROOT}/tmp", exist_ok=True)
    if prepare_qwen4:
        _run("python", "bro_webarena/qwen4_checkpoint.py", QWEN4_SNAPSHOT, QWEN4_PREPARED)
    _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv")
    _run("torchrun", f"--nproc_per_node={nproc}", script, config)
    volume.commit()


@app.local_entrypoint()
def main(config: str, script: str = "scripts/training/sft.py", nproc: int = 2, prepare_qwen4: bool = True) -> None:
    train.remote(script, config, nproc, prepare_qwen4)
