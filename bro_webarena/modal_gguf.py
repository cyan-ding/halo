"""Runs bro_webarena/gguf_delta.py on Modal, where the 111 GB conversion has the disk it needs.

    modal run --detach bro_webarena/modal_gguf.py --merged merged/<name> --output gguf/<name>-delta.gguf

Both paths are relative to the run's volume.
"""

import subprocess
from pathlib import Path

import modal

DATA_ROOT = "/mnt/halo"
QWEN4_SNAPSHOT = f"{DATA_ROOT}/models/Qwen4-35B-A3B"
CHECKOUT = "/checkout"
LLAMA_CPP = "/opt/llama.cpp"
LLAMA_CPP_TAG = "b12977"
REPOSITORY = Path(__file__).resolve().parent.parent

app = modal.App("bro-webarena-gguf")
volume = modal.Volume.from_name("bro-webarena-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .apt_install("git", "cmake", "build-essential")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp {LLAMA_CPP}",
        f"cmake -S {LLAMA_CPP} -B {LLAMA_CPP}/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF"
        f" && cmake --build {LLAMA_CPP}/build --target llama-quantize -j 16",
        f"python -m pip install --no-cache-dir {LLAMA_CPP}/gguf-py",
    )
    .env({"PYTHONPATH": CHECKOUT})
    .add_local_dir(REPOSITORY, CHECKOUT, ignore=[".git", "**/__pycache__", "checkpoints", ".env*"])
)


@app.function(image=image, cpu=32, memory=131072, volumes={DATA_ROOT: volume}, timeout=6 * 3600)
def build_delta(merged: str, output: str) -> None:
    """Write the quantized changed tensors of the merged checkpoint at `merged` to `output`."""
    command = [
        "python",
        "bro_webarena/gguf_delta.py",
        f"{DATA_ROOT}/{merged}",
        QWEN4_SNAPSHOT,
        f"{DATA_ROOT}/{output}",
    ]
    subprocess.run([*command, "--llama-cpp", LLAMA_CPP], cwd=CHECKOUT, check=True)
    volume.commit()


@app.local_entrypoint()
def main(merged: str, output: str) -> None:
    build_delta.remote(merged, output)
