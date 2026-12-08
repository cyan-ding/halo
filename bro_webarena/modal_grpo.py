"""Runs environmental GRPO on Modal: the trainer and its SGLang rollout server in one container.

    modal run --detach bro_webarena/modal_grpo.py --config bro_webarena/configs/qwen4-35b-a3b-webarena-grpo-sft.yaml \
        --worker https://<worker tunnel>

Modal's network between containers is IPv6 only, which Halo's weight sync refuses, so the two share a container
and sync over loopback. The image is Halo's training image with the SGLang image's three self-contained
directories copied in: its virtual environment, the interpreter under it, and the patched engine source.
"""

import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

REPOSITORY = Path(__file__).resolve().parent.parent
CHECKOUT = "/checkout"
DATA_ROOT = "/mnt/halo"
PORT = 30000
TRAIN_GPUS = 2
SGLANG_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
TRAINING_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# The SGLang image's own process environment, which the training image's would otherwise replace.
SGLANG_ENVIRONMENT = {
    "PATH": "/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "VIRTUAL_ENV": "/opt/sglang",
    "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
    "NCCL_CUMEM_ENABLE": "1",
    "HOME": "/root",
}

app = modal.App("bro-webarena-grpo")
volume = modal.Volume.from_name("bro-webarena-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(TRAINING_IMAGE)
    .entrypoint([])
    .dockerfile_commands(
        f"COPY --from={SGLANG_IMAGE} /opt/sglang /opt/sglang",
        f"COPY --from={SGLANG_IMAGE} /opt/python /opt/python",
        f"COPY --from={SGLANG_IMAGE} /sgl-workspace /sgl-workspace",
    )
    .env(
        {
            "PYTHONPATH": CHECKOUT,
            "HF_HOME": f"{DATA_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{DATA_ROOT}/hf/datasets",
            "TMPDIR": f"{DATA_ROOT}/tmp",
            "HALO_DATA_ROOT": DATA_ROOT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
        }
    )
    .add_local_dir(REPOSITORY, CHECKOUT, ignore=[".git", "**/__pycache__", "checkpoints", ".env*"])
)


def _healthy() -> bool:
    try:
        return urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5).status == 200
    except (urllib.error.URLError, OSError):
        return False


def _config_value(config: str, key: str) -> str:
    """The scalar `key` of the config at `config` in the checkout; raises StopIteration if the config lacks it."""
    return next(
        line.split(":", 1)[1].strip()
        for line in Path(CHECKOUT, config).read_text().splitlines()
        if line.startswith(f"{key}:")
    )


def _start_server(model: str, chat_template: str) -> subprocess.Popen:
    """Start SGLang on the GPU after the trainer's and return once it is healthy; raises if it exits first."""
    server = subprocess.Popen(
        [
            "/opt/sglang/bin/python3", "-m", "sglang.launch_server", "--model-path", model,
            "--chat-template", chat_template,
            "--served-model-name", "planner", "--host", "127.0.0.1", "--port", str(PORT), "--tp-size", "1",
            "--mem-fraction-static", "0.85", "--moe-runner-backend", "triton",
        ],
        cwd="/sgl-workspace/sglang",
        env={**SGLANG_ENVIRONMENT, "CUDA_VISIBLE_DEVICES": str(TRAIN_GPUS), "HF_HOME": f"{DATA_ROOT}/hf"},
    )  # fmt: skip
    deadline = time.monotonic() + 30 * 60
    while not _healthy():
        if server.poll() is not None:
            raise RuntimeError(f"the SGLang server exited with code {server.returncode} before it was healthy")
        if time.monotonic() > deadline:
            server.kill()
            raise RuntimeError("the SGLang server was not healthy after 30 minutes")
        time.sleep(5)
    return server


@app.function(
    image=image, gpu=f"B200:{TRAIN_GPUS + 1}", cpu=32, memory=327680, volumes={DATA_ROOT: volume}, timeout=8 * 3600
)
def grpo(config: str, worker: str, max_steps: int, opd_hints: str) -> None:
    """Train `config` against the Bro worker at `worker`; the server serves the config's own model directory under
    the config's own chat template. With `opd_hints`, a path in the checkout, the run is on-policy
    self-distillation toward the policy given those hints."""
    os.makedirs(f"{DATA_ROOT}/tmp", exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    server = _start_server(_config_value(config, "model_name_or_path"), _config_value(config, "chat_template"))
    try:
        # A head started here: a rank that starts Ray itself did not return from ray.init. Its sockets cannot
        # live on the volume TMPDIR points at, and its dashboard does not start in Modal's sandbox. Environment
        # actors inherit the head's environment, not the trainer's, so the worker's address goes to both.
        environment = {**os.environ, "BRO_WEBARENA_WORKER_URL": worker}
        subprocess.run(
            ["ray", "start", "--head", "--disable-usage-stats", "--include-dashboard=false", "--temp-dir=/tmp/ray"],
            check=True,
            env=environment,
        )
        command = [
            "torchrun", f"--nproc_per_node={TRAIN_GPUS}", "bro_webarena/train.py", config,
            f"--rollout_server_url=http://127.0.0.1:{PORT}",
        ]  # fmt: skip
        if max_steps:
            command.append(f"--max_steps={max_steps}")
        if opd_hints:
            command.append(f"--opd_hints={opd_hints}")
        subprocess.run(
            command,
            cwd=CHECKOUT,
            check=True,
            env={
                **environment,
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(TRAIN_GPUS))),
                "RAY_ADDRESS": "auto",
            },
        )
    finally:
        server.terminate()
        volume.commit()


@app.local_entrypoint()
def main(config: str, worker: str, max_steps: int = 0, opd_hints: str = "") -> None:
    grpo.remote(config, worker, max_steps, opd_hints)
