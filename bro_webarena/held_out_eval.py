"""Scores Qwen4-35B-A3B, or it with adapters folded in, on the 146 held-out tasks on one GPU node: three greedy passes,
the sites re-created before each.

    python bro_webarena/held_out_eval.py --work /scratch/bro-eval                                  # the base model
    python bro_webarena/held_out_eval.py --work /scratch/bro-eval --adapter sft3 --adapter grpo-step20

An `--adapter` is a folder of blueplus/bro-webarena-qwen4-adapters or a local adapter directory; adapters fold in the
order given. The node needs Docker with GPU access, network, and about 400 GB free under `--work`. Everything runs
from `--work`: the release, the folded model, the worker's own virtualenv (the worker drives Chromium through
webarena-verified and Bro, which the Halo image does not hold), and one episodes file per pass. The model is
prepared and folded in the Halo image and served by Halo's SGLang image on GPU 0. Prints and writes the pass rate of
each pass and their mean.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from bro_webarena.site_host import WORKER_PORT, sites_script, worker_install_script, worker_start_script  # noqa: E402

RELEASE = "Qwen/Qwen4-35B-A3B"
ADAPTERS_REPO = "blueplus/bro-webarena-qwen4-adapters"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
SGLANG_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
SERVER_PORT = 30000
SERVER_NAME = "bro-eval-sglang"
TASKS = "bro_webarena/data/test.jsonl"
SEEDS = (1, 2, 3)
# Protocol of every held-out number in the submission: six episodes at once, greedy, drive.py's own caps.
CONCURRENCY = 6


def bash(script: str) -> None:
    subprocess.run(["bash", "-c", script], check=True)


def in_halo_image(args: argparse.Namespace, command: str) -> None:
    """Runs `command` in the Halo image with the checkout at /workspace and `--work` at its own path."""
    image, work = args.halo_image, args.work
    bash(
        f"{args.docker} run --rm -v {REPOSITORY}:/workspace -v {work}:{work} -w /workspace -e PYTHONPATH=/workspace "
        f"-e HF_HOME={work}/hf {image} bash -lc '{command}'"
    )


def build_model(args: argparse.Namespace) -> Path:
    """The directory SGLang serves: the release in the layout Halo loads, with each adapter folded in when given."""
    work, release, prepared = args.work, args.work / "release", args.work / "prepared"
    steps = []
    if not (release / "config.json").exists():
        steps.append(f"hf download {RELEASE} --local-dir {release} --max-workers 16")
    if not prepared.exists():
        steps.append(f"python bro_webarena/qwen4_checkpoint.py {release} {prepared}")
    if not args.adapter:
        if steps:
            in_halo_image(args, " && ".join(steps))
        return prepared
    adapters = []
    for adapter in args.adapter:
        local = Path(adapter)
        if not local.is_dir():
            local = work / "adapters" / adapter
            steps.append(f"hf download {ADAPTERS_REPO} --include \"{adapter}/*\" --local-dir {work / 'adapters'}")
        adapters.append(str(local.resolve()))
    model = work / ("model-" + "-".join(Path(adapter).name for adapter in args.adapter))
    if not (model / "model-folded.safetensors").exists():
        steps.append(f"python bro_webarena/fold_adapters.py {release} {model} {' '.join(adapters)}")
        # The tokenizer and processor files the prepared directory carries in place of the release's remote code.
        steps.append(
            f"for path in {prepared}/*; do case $(basename $path) in "
            f"*.safetensors|model.safetensors.index.json|config.json) ;; *) cp -L $path {model}/ ;; esac; done"
        )
    if steps:
        in_halo_image(args, " && ".join(steps))
    return model


def healthy(url: str) -> bool:
    try:
        return urllib.request.urlopen(url, timeout=5).status == 200
    except (urllib.error.URLError, OSError):
        return False


def serve(args: argparse.Namespace, model: Path) -> None:
    """Starts SGLang on GPU 0 and returns once it answers; raises when it exits or takes over 30 minutes."""
    bash(f"{args.docker} rm -f {SERVER_NAME} >/dev/null 2>&1 || true")
    template = args.work / "release" / "tokenizer-compat" / "chat_template.jinja"
    bash(
        f"{args.docker} run -d --name {SERVER_NAME} --gpus device=0 --ipc=host --network host -v {args.work}:{args.work} "
        f"-e NCCL_CUMEM_ENABLE=1 {args.sglang_image} python3 -m sglang.launch_server --model-path {model} "
        f"--chat-template {template} --served-model-name planner --host 127.0.0.1 --port {SERVER_PORT} "
        f"--tp-size 1 --mem-fraction-static 0.85 --moe-runner-backend triton > /dev/null"
    )
    deadline = time.monotonic() + 30 * 60
    while not healthy(f"http://127.0.0.1:{SERVER_PORT}/health"):
        running = subprocess.run(
            [*args.docker.split(), "inspect", "-f", "{{.State.Running}}", SERVER_NAME], capture_output=True, text=True
        ).stdout.strip()
        if running != "true" or time.monotonic() > deadline:
            bash(f"{args.docker} logs --tail 30 {SERVER_NAME}")
            raise RuntimeError("SGLang did not become healthy")
        time.sleep(10)


def run_passes(args: argparse.Namespace, venv: Path) -> list[dict]:
    """Three greedy passes over the held-out tasks, the sites re-created before each; one summary per pass."""
    summaries = []
    for seed in SEEDS:
        bash(sites_script(args.docker))
        episodes = args.work / f"episodes-seed{seed}.jsonl"
        episodes.unlink(missing_ok=True)
        result = subprocess.run(
            [str(venv / "bin" / "python"), str(REPOSITORY / "bro_webarena" / "drive.py"),
             "--worker", f"http://127.0.0.1:{WORKER_PORT}", "--base-url", f"http://127.0.0.1:{SERVER_PORT}/v1",
             "--model", "planner", "--tasks", str(REPOSITORY / TASKS), "--out", str(episodes),
             "--concurrency", str(CONCURRENCY), "--seed", str(seed), "--keep-turns"],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
        summary = json.loads(result.stdout)
        summaries.append({"seed": seed, **summary})
        sys.stdout.write(f"pass {seed}: {summary['solved']} of {summary['episodes']} solved\n")
        sys.stdout.flush()
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="scratch directory, about 400 GB")
    parser.add_argument("--adapter", action="append", default=[], help="adapter folder or directory; repeatable")
    parser.add_argument("--halo-image", default=HALO_IMAGE, help="the Halo image for the node's GPU")
    parser.add_argument("--sglang-image", default=SGLANG_IMAGE)
    parser.add_argument("--output", type=Path, help="JSON file for the per-pass summaries (default: under --work)")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    venv, bro = args.work / "worker-venv", args.work / "bro"
    root = "" if subprocess.run(["id", "-u"], capture_output=True, text=True).stdout.strip() == "0" else "sudo"
    args.docker = f"{root} docker".strip()
    bash(worker_install_script(str(venv), str(bro), docker=args.docker, root=root))
    model = build_model(args)
    serve(args, model)
    bash(sites_script(args.docker))
    bash(worker_start_script(str(venv), str(bro), str(REPOSITORY), str(args.work / "worker.log")))
    summaries = run_passes(args, venv)
    judged = [summary for summary in summaries if summary["pass_rate"] is not None]
    mean = round(100 * sum(summary["pass_rate"] for summary in judged) / len(judged), 1) if judged else None
    report = {"model": str(model), "adapters": args.adapter, "passes": summaries, "pass_rate_percent": mean}
    output = args.output or args.work / "held_out_eval.json"
    output.write_text(json.dumps(report, indent=1) + "\n")
    sys.stdout.write(f"pass rate over {len(judged)} passes: {mean}%; written to {output}\n")


if __name__ == "__main__":
    main()
