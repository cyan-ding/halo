"""Serves a model from Halo's SGLang image on one Modal GPU and prints an OpenAI-compatible address.

    modal run --detach bro_webarena/modal_serve.py --model /root/models/qwen4-35b-a3b-exp --hours 2

The server is the one training syncs weights into, so an eval through it scores what a run trained. A model path
under /root/models/qwen4-35b-a3b-exp is prepared from the Qwen4 release on the volume first.
"""

import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

DATA_ROOT = "/mnt/halo"
QWEN4_SNAPSHOT = f"{DATA_ROOT}/models/Qwen4-35B-A3B"
QWEN4_PREPARED = "/root/models/qwen4-35b-a3b-exp"
PORT = 30000
PACKAGE = Path(__file__).resolve().parent

app = modal.App("bro-webarena-serve")
volume = modal.Volume.from_name("bro-webarena-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0")
    .entrypoint([])
    # The image's PYTHONPATH loads Halo's server patches first, so Modal's own client must come from the image.
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": f"{DATA_ROOT}/hf", "NCCL_CUMEM_ENABLE": "1"})
    .add_local_file(PACKAGE / "qwen4_checkpoint.py", "/opt/bro_webarena/qwen4_checkpoint.py")
)


def _healthy() -> bool:
    try:
        return urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5).status == 200
    except (urllib.error.URLError, OSError):
        return False


@app.function(image=image, gpu="B200", cpu=8, memory=131072, volumes={DATA_ROOT: volume}, timeout=24 * 3600)
def serve(model: str, hours: float, served_name: str) -> None:
    """Serve `model` under `served_name` for `hours`, then stop; raises if the server exits or never gets healthy."""
    if model == QWEN4_PREPARED:
        subprocess.run(
            ["python3", "/opt/bro_webarena/qwen4_checkpoint.py", QWEN4_SNAPSHOT, QWEN4_PREPARED], check=True
        )
    server = subprocess.Popen(
        [
            "python3", "-m", "sglang.launch_server", "--model-path", model, "--served-model-name", served_name,
            "--host", "0.0.0.0", "--port", str(PORT), "--tp-size", "1", "--mem-fraction-static", "0.85",
            "--moe-runner-backend", "triton",
        ]
    )  # fmt: skip
    with modal.forward(PORT) as tunnel:
        deadline = time.monotonic() + 30 * 60
        while not _healthy():
            if server.poll() is not None:
                raise RuntimeError(f"the SGLang server exited with code {server.returncode} before it was healthy")
            if time.monotonic() > deadline:
                server.kill()
                raise RuntimeError("the SGLang server was not healthy after 30 minutes")
            time.sleep(5)
        sys.stdout.write(f"endpoint: {tunnel.url}/v1\n")
        sys.stdout.flush()
        try:
            server.wait(timeout=hours * 3600)
        except subprocess.TimeoutExpired:
            server.terminate()


@app.local_entrypoint()
def main(model: str, hours: float = 2.0, served_name: str = "planner") -> None:
    serve.remote(model, hours, served_name)
