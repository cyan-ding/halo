"""Runs environmental GRPO on a RunPod pod: the trainer on two GPUs and its SGLang rollout server on the third.

    python bro_webarena/runpod_grpo.py up                      # create the pod, wait for SSH
    python bro_webarena/runpod_grpo.py bootstrap --worker-key ~/.ssh/bro_site
    python bro_webarena/runpod_grpo.py run --config bro_webarena/configs/<config>.yaml --worker-ssh ubuntu@<site host>
    python bro_webarena/runpod_grpo.py watch --fetch-to ~/bro-results/runpod   # stall guard: fetch, then terminate
    python bro_webarena/runpod_grpo.py evaluate --config <config> --worker-ssh ubuntu@<host> --checkpoint step50=<dir>
    python bro_webarena/runpod_grpo.py status | fetch --to <dir> | down

A pod runs no Docker, so the WebArena sites and Bro's worker live on a separate host; the pod reaches the worker
through an SSH tunnel to that host's 127.0.0.1:8010. The pod starts from Halo's training image, and the SGLang
image's self-contained directories are copied in from the registry, as bro_webarena/modal_grpo.py's image does.
The pod's id and SSH address are kept in POD_STATE. `RUNPOD_API_KEY` is read from the environment or the
checkout's `.env`.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPOSITORY = Path(__file__).resolve().parent.parent
API_URL = "https://api.runpod.io/graphql"
POD_STATE = Path.home() / ".bro_runpod_pod.json"
SSH_KEY = Path.home() / ".ssh" / "bro_runpod"
CHECKOUT = "/checkout"
DATA_ROOT = "/data"
RELEASE = "Qwen/Qwen4-35B-A3B"
SNAPSHOT = f"{DATA_ROOT}/models/Qwen4-35B-A3B"
PREPARED = f"{DATA_ROOT}/models/qwen4-35b-a3b-exp"
ADAPTER = f"{DATA_ROOT}/adapters/sft3"
MERGED = f"{DATA_ROOT}/merged/sft3"
LOGS = f"{DATA_ROOT}/logs"
# The run's dataset: the training pool as `train` and the read-only held-out tasks as `test`, saved for Halo's loader.
TASKS = f"{DATA_ROOT}/tasks"
TRAIN_ROWS = "bro_webarena/data/read_only/train_pool.jsonl"
TEST_ROWS = "bro_webarena/data/read_only/test.jsonl"
WORKER_KEY = "/root/.ssh/worker_key"
SERVER_PORT = 30000
WORKER_PORT = 8010
TRAIN_GPUS = 2
SGLANG_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Tried in order of price for the run, each with the Halo image its architecture needs: community cloud first, since
# RunPod's secure cloud charges 35% to 65% more for the same GPU. Three GPUs: two train, one serves.
GPU_CHOICES = (
    ("NVIDIA B200", BLACKWELL_IMAGE, "COMMUNITY"),
    ("NVIDIA B300 SXM6 AC", BLACKWELL_IMAGE, "COMMUNITY"),
    ("NVIDIA B200", BLACKWELL_IMAGE, "SECURE"),
    ("NVIDIA B300 SXM6 AC", BLACKWELL_IMAGE, "SECURE"),
    ("NVIDIA H200", HOPPER_IMAGE, "COMMUNITY"),
)
# The Halo image has no SSH server: the pod installs one, authorizes PUBLIC_KEY and idles.
POD_START = (
    "bash -c 'apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server rsync tmux "
    '&& mkdir -p /root/.ssh /run/sshd && echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys '
    "&& chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && /usr/sbin/sshd && sleep infinity'"
)
SSH_OPTIONS = ("-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR")

DEPLOY = """mutation Deploy($input: PodFindAndDeployOnDemandInput) {
  podFindAndDeployOnDemand(input: $input) { id costPerHr machine { gpuDisplayName } }
}"""
POD = """query Pod($input: PodFilter) {
  pod(input: $input) { id desiredStatus runtime { ports { ip isIpPublic privatePort publicPort } } }
}"""
TERMINATE = "mutation Terminate($input: PodTerminateInput!) { podTerminate(input: $input) }"
BALANCE = "{ myself { clientBalance currentSpendPerHr } }"

# Runs on the pod at bootstrap: SGLang from its image without Docker, the release, and the merged round-3 model.
BOOTSTRAP = f"""set -euo pipefail
mkdir -p {DATA_ROOT}/tmp {LOGS} {DATA_ROOT}/hf {DATA_ROOT}/runs
export HF_HOME={DATA_ROOT}/hf HF_XET_HIGH_PERFORMANCE=1 TMPDIR={DATA_ROOT}/tmp
if [ ! -x /opt/sglang/bin/python3 ]; then
  curl -sL https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz \\
    | tar -xz -C /usr/local/bin crane
  crane export --platform linux/amd64 {SGLANG_IMAGE} - | tar -x -C / opt/sglang opt/python sgl-workspace &
  EXTRACT=$!
fi
hf download {RELEASE} --local-dir {SNAPSHOT} --max-workers 16 > {LOGS}/download.log 2>&1
[ -z "${{EXTRACT:-}}" ] || wait $EXTRACT
test -x /opt/sglang/bin/python3
cd {CHECKOUT}
export PYTHONPATH={CHECKOUT}
python -c "from datasets import load_dataset; load_dataset('json', data_files={{'train': '{CHECKOUT}/{TRAIN_ROWS}', \\
  'test': '{CHECKOUT}/{TEST_ROWS}'}}).save_to_disk('{TASKS}')"
[ -d {PREPARED} ] || python bro_webarena/qwen4_checkpoint.py {SNAPSHOT} {PREPARED}
if [ ! -f {MERGED}/model-folded.safetensors ]; then
  python bro_webarena/fold_adapters.py {SNAPSHOT} {MERGED} {ADAPTER}
  # The tokenizer and processor files the prepared directory carries in place of the release's remote code.
  for path in {PREPARED}/*; do
    name=$(basename "$path")
    case "$name" in *.safetensors|model.safetensors.index.json|config.json) ;; *) [ -e {MERGED}/"$name" ] || cp -L "$path" {MERGED}/"$name" ;; esac
  done
fi
echo BOOTSTRAP_DONE
"""

# Shared by the run and the eval scripts on the pod: the image environment, the tunnel to the worker, and `serve`,
# which starts SGLang on a model, GPU and port and returns once it is healthy.
IMAGE_PRELUDE = """set -uo pipefail
# An SSH session does not inherit the image's environment (Triton's CUDA paths, CUDA_HOME, NCCL); PID 1 holds it.
while IFS= read -r -d '' pair; do export "$pair"; done < /proc/1/environ
export PYTHONPATH={checkout} HF_HOME={data}/hf HF_DATASETS_CACHE={data}/hf/datasets TMPDIR={data}/tmp
export HALO_DATA_ROOT={data} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIST_NCCL_TIMEOUT_MINUTES=60
rm -f {logs}/exit_code
fail() {{ echo "$1"; echo 1 > {logs}/exit_code; exit 1; }}
"""
POD_PRELUDE = """export BRO_WEBARENA_WORKER_URL=http://127.0.0.1:{worker_port}
(while true; do
   ssh -N -i {worker_key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 \\
     -o ExitOnForwardFailure=yes -L {worker_port}:127.0.0.1:{worker_port} {worker_ssh}
   sleep 5
 done) > {logs}/tunnel.log 2>&1 &
until curl -sf $BRO_WEBARENA_WORKER_URL/health > /dev/null; do sleep 5; done
echo "worker reachable"
serve() {{  # model gpu port log
  (cd /sgl-workspace/sglang && env -i HOME=/root VIRTUAL_ENV=/opt/sglang NCCL_CUMEM_ENABLE=1 HF_HOME={data}/hf \\
     PATH=/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \\
     LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 CUDA_VISIBLE_DEVICES=$2 \\
     /opt/sglang/bin/python3 -m sglang.launch_server --model-path $1 --chat-template {template} \\
     --served-model-name planner --host 127.0.0.1 --port $3 --tp-size 1 --mem-fraction-static 0.85 \\
     --moe-runner-backend triton) > $4 2>&1 &
  local server=$!
  until curl -sf http://127.0.0.1:$3/health > /dev/null; do
    kill -0 $server 2>/dev/null || {{ echo "SGLang on $1 exited before it was healthy"; echo 1 > {logs}/exit_code; exit 1; }}
    sleep 5
  done
  echo "server healthy: $1 on GPU $2"
}}
"""

# Runs on the pod in tmux: SGLang on the last GPU, a Ray head, then the trainer.
RUN = """serve {model} {server_gpu} {port} {logs}/sglang.log
ray stop --force > /dev/null 2>&1
ray start --head --disable-usage-stats --include-dashboard=false --temp-dir=/tmp/ray
cd {checkout}
CUDA_VISIBLE_DEVICES={train_gpus} RAY_ADDRESS=auto torchrun --nproc_per_node={nproc} bro_webarena/train.py {config} \\
  --rollout_server_url=http://127.0.0.1:{port} {extra}
STATUS=$?
echo $STATUS > {logs}/exit_code
exit $STATUS
"""

# Runs on the pod in tmux: folds each trained adapter onto the round-3 model, serves every model on its own GPU, and
# scores them all on the held-out split at once. Results land under {data}/runs/evals, which `fetch` copies.
EVALUATE = """cd {checkout}
score() {{  # name port examples samples output
  python bro_webarena/evaluate.py --training_config {config} --dataset {tasks} --split test --context_fields task_id \\
    --id_field task_id --group_by site --num_examples $3 --num_samples $4 --max_workers {workers} \\
    --base_url http://127.0.0.1:$2/v1 --model planner --output_path $5.json --save_trajectories $5-trajectories.jsonl
}}
# The eval's own parser on the real argument line, before any fold or server.
python -c "import sys; sys.argv = sys.argv[1:]; from scripts.environments.inference.eval_env import parse_args; parse_args()" \\
  bro_webarena/evaluate.py --training_config {config} --dataset {tasks} --split test --context_fields task_id \\
  --id_field task_id --group_by site --num_examples 0 --num_samples {samples} --max_workers {workers} \\
  --base_url http://127.0.0.1:30000/v1 --model planner --output_path x.json --save_trajectories x.jsonl \\
  || fail "the eval arguments do not parse"
python -m pytest -q -p no:cacheprovider bro_webarena/tests/test_fold_adapters.py || fail "the fold test failed"
for spec in {folds}; do
  name=${{spec%%=*}}; adapter=${{spec#*=}}
  if [ ! -f {data}/merged/$name/model-folded.safetensors ]; then
    python bro_webarena/fold_adapters.py {snapshot} {data}/merged/$name {base_adapter} $adapter || fail "fold $name failed"
    for path in {merged}/*; do
      case "$(basename "$path")" in *.safetensors|model.safetensors.index.json|config.json) ;; *) cp -L "$path" {data}/merged/$name/ ;; esac
    done
  fi
done
mkdir -p {data}/runs/evals
gpu=0
SERVERS=""
for name in {names}; do
  curl -sf http://127.0.0.1:$((30000 + gpu))/health > /dev/null || serve {data}/merged/$name $gpu $((30000 + gpu)) {logs}/sglang-$name.log &
  SERVERS="$SERVERS $!"
  gpu=$((gpu + 1))
done
# Not a bare `wait`: the worker tunnel's loop is a background job that never ends.
for job in $SERVERS; do wait $job; done
[ ! -f {logs}/exit_code ] || exit 1
score sft3 30000 1 1 {data}/runs/evals/smoke > {logs}/eval-smoke.log 2>&1 || fail "the one-episode smoke eval failed"
echo "smoke eval passed"
gpu=0
EVALS=""
for name in {names}; do
  score $name $((30000 + gpu)) 0 {samples} {data}/runs/evals/$name > {logs}/eval-$name.log 2>&1 &
  EVALS="$EVALS $!"
  gpu=$((gpu + 1))
done
STATUS=0
for job in $EVALS; do wait $job || STATUS=1; done
echo "evals finished: $STATUS"
echo $STATUS > {logs}/exit_code
exit $STATUS
"""


# Runs on the pod in tmux: builds llama.cpp, fetches the reference build, folds each checkpoint onto the round-3 model
# and quantizes every model whole like the reference. The builds land under {data}/runs/gguf, which `fetch` copies.
QUANTIZE = """cd {checkout}
if [ ! -x {llama}/build/bin/llama-imatrix ]; then
  git clone -q --depth 1 --branch {llama_tag} https://github.com/ggml-org/llama.cpp {llama} || fail "llama.cpp clone failed"
  cmake -S {llama} -B {llama}/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={cuda_arch} -DLLAMA_CURL=OFF \\
    > {logs}/llama-build.log 2>&1 || fail "llama.cpp configure failed"
  cmake --build {llama}/build -j --target llama-quantize llama-imatrix llama-cli >> {logs}/llama-build.log 2>&1 \\
    || fail "llama.cpp build failed"
fi
pip install -q -e {llama}/gguf-py sentencepiece protobuf > /dev/null || fail "gguf install failed"
for attempt in 1 2 3 4 5; do
  missing=$(python {llama}/convert_hf_to_gguf.py --help 2>&1 | sed -n "s/.*No module named '\\([^'.]*\\).*/\\1/p" | head -1)
  [ -z "$missing" ] && break
  pip install -q "$missing" > /dev/null || fail "the converter needs $missing, which did not install"
done
python {llama}/convert_hf_to_gguf.py --help > /dev/null || fail "the converter does not start"
hf download {reference_repo} --include '*{reference_quant}*' --local-dir {data}/reference > {logs}/reference.log 2>&1 \\
  || fail "reference download failed"
REFERENCE=$(find {data}/reference -name '*{reference_quant}*.gguf' | sort)
[ -n "$REFERENCE" ] || fail "no reference shards under {data}/reference"
for spec in {folds}; do
  name=${{spec%%=*}}; adapter=${{spec#*=}}
  [ -f {data}/merged/$name/model-folded.safetensors ] || python bro_webarena/fold_adapters.py {snapshot} \\
    {data}/merged/$name {base_adapter} $adapter || fail "fold $name failed"
done
mkdir -p {data}/runs/gguf
for name in {names}; do
  output={data}/runs/gguf/qwen4-$name-{reference_quant}.gguf
  [ -f $output ] && continue
  python bro_webarena/gguf_quantize.py {data}/merged/$name {snapshot} $REFERENCE --calibration {calibration} \\
    --output $output --llama-cpp {llama} --work {data}/work-$name > {logs}/quantize-$name.log 2>&1 \\
    || fail "quantizing $name failed"
  rm -rf {data}/work-$name
  echo "built $output"
done
echo 0 > {logs}/exit_code
"""


def read_api_key() -> str:
    """`RUNPOD_API_KEY` from the environment, else from the checkout's `.env`; raises when neither has it."""
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    env_file = REPOSITORY / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "RUNPOD_API_KEY":
                return value.strip().strip("'\"")
    raise SystemExit("RUNPOD_API_KEY is not set: export it or add it to the checkout's .env")


def graphql(query: str, variables: dict | None = None) -> dict:
    """The `data` of a RunPod GraphQL call; raises with the API's messages on an error."""
    response = httpx.post(
        API_URL, params={"api_key": read_api_key()}, json={"query": query, "variables": variables or {}}, timeout=60
    )
    body = response.json()
    if body.get("errors"):
        raise RuntimeError("; ".join(error["message"] for error in body["errors"]))
    response.raise_for_status()
    return body["data"]


def ensure_ssh_key() -> str:
    if not SSH_KEY.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-q", "-f", str(SSH_KEY)], check=True)
    return SSH_KEY.with_suffix(".pub").read_text().strip()


def load_state() -> dict:
    if not POD_STATE.exists():
        raise SystemExit(f"no pod recorded in {POD_STATE}: run `up` first")
    return json.loads(POD_STATE.read_text())


def ssh_command(state: dict) -> list[str]:
    return ["ssh", "-i", str(SSH_KEY), "-p", str(state["port"]), *SSH_OPTIONS, f"root@{state['host']}"]


def on_pod(state: dict, script: str, *, check: bool = True, capture: bool = False) -> str:
    """Run `script` under bash on the pod; return its output when `capture`."""
    result = subprocess.run(
        [*ssh_command(state), "bash -s"], input=script, text=True, check=check, capture_output=capture
    )
    return result.stdout if capture else ""


def rsync(state: dict, *paths: str) -> None:
    transport = " ".join(["ssh", "-i", str(SSH_KEY), "-p", str(state["port"]), *SSH_OPTIONS])
    subprocess.run(["rsync", "-az", "--no-owner", "--no-group", "--info=stats1", "-e", transport, *paths], check=True)


def balance() -> str:
    me = graphql(BALANCE)["myself"]
    return f"balance ${me['clientBalance']:.2f}, spending ${me['currentSpendPerHr']:.2f}/h"


def deploy(name: str, disk_gb: int, choices: tuple, gpu_count: int, min_vcpu: int, min_memory_gb: int) -> dict:
    """Deploy the first GPU choice with capacity; raises when none has any."""
    public_key = ensure_ssh_key()
    failures = []
    for gpu, image, cloud in choices:
        pod_input = {
            "cloudType": cloud,
            "gpuTypeId": gpu,
            "gpuCount": gpu_count,
            "name": name,
            "imageName": image,
            "containerDiskInGb": disk_gb,
            "volumeInGb": 0,
            "minVcpuCount": min_vcpu,
            "minMemoryInGb": min_memory_gb,
            "ports": "22/tcp",
            "supportPublicIp": True,
            "dockerArgs": POD_START,
            "env": [{"key": "PUBLIC_KEY", "value": public_key}],
        }
        try:
            pod = graphql(DEPLOY, {"input": pod_input})["podFindAndDeployOnDemand"]
        except RuntimeError as error:
            failures.append(f"{gpu} ({cloud}): {error}")
            continue
        if pod:
            return {"id": pod["id"], "gpu": gpu, "image": image, "cost_per_hour": pod["costPerHr"]}
        failures.append(f"{gpu} ({cloud}): no pod returned")
    raise SystemExit("no GPU choice had capacity:\n" + "\n".join(failures))


def wait_for_ssh(pod_id: str, timeout: float = 1800) -> tuple[str, int]:
    """The public address of the pod's port 22 once an SSH login there succeeds; raises after `timeout`."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pod = graphql(POD, {"input": {"podId": pod_id}})["pod"]
        ports = ((pod or {}).get("runtime") or {}).get("ports") or []
        address = next((p for p in ports if p["privatePort"] == 22 and p["isIpPublic"]), None)
        if address is not None:
            probe = {"host": address["ip"], "port": address["publicPort"]}
            login = subprocess.run(
                [*ssh_command(probe), "-o", "ConnectTimeout=10", "true"], capture_output=True, check=False
            )
            if login.returncode == 0:
                return address["ip"], address["publicPort"]
        time.sleep(15)
    raise SystemExit(
        f"pod {pod_id} had no SSH login after {timeout / 60:.0f} minutes; it is still billing: run `down`"
    )


def command_up(args: argparse.Namespace) -> None:
    if POD_STATE.exists():
        raise SystemExit(f"{POD_STATE} already records a pod: run `down` first, or remove it if that pod is gone")
    sys.stdout.write(balance() + "\n")
    choices = GPU_CHOICES
    if args.gpu_type:
        image = BLACKWELL_IMAGE if " B" in args.gpu_type else HOPPER_IMAGE
        choices = ((args.gpu_type, image, args.cloud),)
    state = deploy(args.name, args.disk_gb, choices, args.gpu_count, args.min_vcpu, args.min_memory_gb)
    POD_STATE.write_text(json.dumps(state, indent=2))
    sys.stdout.write(f"pod {state['id']}: {args.gpu_count}x {state['gpu']} at ${state['cost_per_hour']}/h; waiting for SSH\n")
    state["host"], state["port"] = wait_for_ssh(state["id"])
    POD_STATE.write_text(json.dumps(state, indent=2))
    sys.stdout.write(shlex.join(ssh_command(state)) + "\n")


def command_bootstrap(args: argparse.Namespace) -> None:
    state = load_state()
    on_pod(state, f"mkdir -p {CHECKOUT} {ADAPTER} /root/.ssh")
    rsync(
        state, "--exclude=.git", "--exclude=.env*", "--exclude=__pycache__", "--exclude=checkpoints",
        f"{REPOSITORY}/", f"root@{state['host']}:{CHECKOUT}/",
    )  # fmt: skip
    rsync(state, f"{args.adapter}/", f"root@{state['host']}:{ADAPTER}/")
    if args.worker_key:
        rsync(state, str(args.worker_key), f"root@{state['host']}:{WORKER_KEY}")
        on_pod(state, f"chmod 600 {WORKER_KEY}")
    on_pod(state, BOOTSTRAP)


def command_run(args: argparse.Namespace) -> None:
    state = load_state()
    gpus = len(on_pod(state, "nvidia-smi -L", capture=True).splitlines())
    if gpus != TRAIN_GPUS + 1:
        raise SystemExit(f"the pod has {gpus} GPUs, not {TRAIN_GPUS + 1}")
    extra = []
    if args.max_steps:
        extra.append(f"--max_steps={args.max_steps}")
    if args.opd_hints:
        if args.opd_beta is None:
            raise SystemExit("--opd-hints needs --opd-beta: the distillation weight has no safe default")
        extra += [f"--opd_hints={args.opd_hints}", f"--opd_beta={args.opd_beta}"]
    extra += args.override
    script = RUN.format(
        checkout=CHECKOUT, logs=LOGS, server_gpu=TRAIN_GPUS, model=MERGED, port=SERVER_PORT,
        train_gpus=",".join(map(str, range(TRAIN_GPUS))), nproc=TRAIN_GPUS, config=args.config,
        extra=shlex.join(extra),
    )  # fmt: skip
    start_on_pod(state, worker_prelude(args) + script)


def worker_prelude(args: argparse.Namespace) -> str:
    return POD_PRELUDE.format(
        data=DATA_ROOT, logs=LOGS, worker_port=WORKER_PORT, worker_key=WORKER_KEY, worker_ssh=args.worker_ssh,
        template=args.chat_template,
    )  # fmt: skip


def start_on_pod(state: dict, script: str) -> None:
    """Writes the image prelude and `script` to the pod as one file and runs it in tmux, logging to run.log."""
    prelude = IMAGE_PRELUDE.format(checkout=CHECKOUT, data=DATA_ROOT, logs=LOGS)
    on_pod(state, f"mkdir -p {LOGS} && cat > {DATA_ROOT}/run.sh <<'RUN_EOF'\n{prelude}{script}RUN_EOF\n")
    on_pod(
        state,
        f"tmux kill-session -t grpo 2>/dev/null; tmux new -d -s grpo 'bash {DATA_ROOT}/run.sh > {LOGS}/run.log 2>&1'",
    )
    sys.stdout.write(f"started; follow with: {shlex.join(ssh_command(state))} tail -f {LOGS}/run.log\n")


def command_evaluate(args: argparse.Namespace) -> None:
    """Copies each named adapter to the pod and starts the eval of the round-3 model and every folded checkpoint."""
    state = load_state()
    checkpoints = dict(spec.split("=", 1) for spec in args.checkpoint)
    if len(checkpoints) + 1 > TRAIN_GPUS + 1:
        raise SystemExit(f"{len(checkpoints)} checkpoints and the round-3 model need more than the pod's GPUs")
    folds = copy_adapters(state, checkpoints)
    script = EVALUATE.format(
        checkout=CHECKOUT, data=DATA_ROOT, logs=LOGS, snapshot=SNAPSHOT, base_adapter=ADAPTER, merged=MERGED,
        folds=" ".join(folds), names=" ".join(["sft3", *checkpoints]), config=args.config, tasks=TASKS,
        samples=args.samples, workers=args.workers,
    )  # fmt: skip
    start_on_pod(state, worker_prelude(args) + script)


def copy_adapters(state: dict, checkpoints: dict[str, str]) -> list[str]:
    """Copies each named local adapter directory to the pod; returns `name=remote dir` for the scripts' fold loop."""
    folds = []
    for name, local in checkpoints.items():
        remote = f"{DATA_ROOT}/adapters/{name}"
        on_pod(state, f"mkdir -p {remote}")
        files = [str(Path(local) / file) for file in ("adapter_config.json", "adapter_model.safetensors")]
        rsync(state, *files, f"root@{state['host']}:{remote}/")
        folds.append(f"{name}={remote}")
    return folds


def command_quantize(args: argparse.Namespace) -> None:
    """Copies the checkpoints and calibration trajectories to the pod and starts the 2-bit builds."""
    state = load_state()
    checkpoints = dict(spec.split("=", 1) for spec in args.checkpoint)
    folds = copy_adapters(state, checkpoints)
    calibration = f"{DATA_ROOT}/calibration.jsonl"
    rsync(state, str(args.calibration), f"root@{state['host']}:{calibration}")
    script = QUANTIZE.format(
        checkout=CHECKOUT, data=DATA_ROOT, logs=LOGS, snapshot=SNAPSHOT, base_adapter=ADAPTER,
        folds=" ".join(folds), names=" ".join(["sft3", *checkpoints]), calibration=calibration,
        llama=f"{DATA_ROOT}/llama.cpp", llama_tag=args.llama_tag, cuda_arch=args.cuda_arch,
        reference_repo=args.reference_repo, reference_quant=args.reference_quant,
    )  # fmt: skip
    start_on_pod(state, script)


def command_status(args: argparse.Namespace) -> None:
    state = load_state()
    sys.stdout.write(balance() + "\n")
    on_pod(
        state,
        f"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; "
        f"cat {LOGS}/exit_code 2>/dev/null && echo '(exit code)'; tail -n {args.lines} {LOGS}/run.log",
        check=False,
    )


def command_fetch(args: argparse.Namespace) -> None:
    state = load_state()
    args.to.mkdir(parents=True, exist_ok=True)
    rsync(state, f"root@{state['host']}:{DATA_ROOT}/runs", f"root@{state['host']}:{LOGS}", f"{args.to}/")


def command_down(args: argparse.Namespace) -> None:
    state = load_state()
    graphql(TERMINATE, {"input": {"podId": state["id"]}})
    POD_STATE.unlink()
    sys.stdout.write(f"terminated pod {state['id']}; {balance()}\n")


def command_watch(args: argparse.Namespace) -> None:
    """Every few minutes: when the run has exited, or its log has not grown for `--stall-minutes`, fetch the run's
    files and terminate the pod."""
    state = load_state()
    while True:
        probe = on_pod(
            state, f"cat {LOGS}/exit_code 2>/dev/null || echo running; echo $(( $(date +%s) - $(stat -c %Y {LOGS}/run.log) ))",
            check=False, capture=True,
        ).split()  # fmt: skip
        if len(probe) == 2:
            exit_code, idle_seconds = probe[0], int(probe[1])
            sys.stdout.write(f"{time.strftime('%H:%M:%S')} {exit_code} idle {idle_seconds}s; {balance()}\n")
            if exit_code != "running" or idle_seconds > args.stall_minutes * 60:
                command_fetch(argparse.Namespace(to=args.fetch_to))
                command_down(args)
                return
        sys.stdout.flush()
        time.sleep(args.interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("up", help="create the pod and wait for SSH")
    up.add_argument("--name", default="bro-webarena-grpo")
    up.add_argument("--disk-gb", type=int, default=600)
    up.add_argument("--gpu-type", help="one RunPod GPU type in place of the training choices")
    up.add_argument("--gpu-count", type=int, default=TRAIN_GPUS + 1)
    up.add_argument("--cloud", default="COMMUNITY", choices=("COMMUNITY", "SECURE"), help="with --gpu-type")
    up.add_argument("--min-vcpu", type=int, default=32)
    up.add_argument("--min-memory-gb", type=int, default=300)
    bootstrap = commands.add_parser("bootstrap", help="copy the checkout and adapter, install SGLang, build the model")
    bootstrap.add_argument("--adapter", type=Path, default=Path.home() / "bro-results/grpo/adapters/sft3")
    bootstrap.add_argument("--worker-key", type=Path, help="private key the pod logs in to the site host with")
    run = commands.add_parser("run", help="start SGLang, Ray and the trainer in a tmux session on the pod")
    run.add_argument("--config", required=True, help="config path inside the checkout")
    run.add_argument("--worker-ssh", required=True, help="user@host of the site host running bro_webarena.worker")
    run.add_argument("--chat-template", default=f"{SNAPSHOT}/tokenizer-compat/chat_template.jinja")
    run.add_argument("--max-steps", type=int, default=0)
    run.add_argument("--opd-hints", help="hints JSONL inside the checkout; turns on the distillation term")
    run.add_argument("--opd-beta", type=float, help="the distillation weight; required with --opd-hints")
    run.add_argument("override", nargs="*", help="extra --key=value overrides for the Halo script, after --")
    evaluate = commands.add_parser("evaluate", help="score the round-3 model and folded checkpoints on the test split")
    evaluate.add_argument("--config", required=True, help="the run's config inside the checkout: environment, sampling")
    evaluate.add_argument("--worker-ssh", required=True, help="user@host of the site host running bro_webarena.worker")
    evaluate.add_argument("--chat-template", default=f"{SNAPSHOT}/tokenizer-compat/chat_template.jinja")
    evaluate.add_argument("--checkpoint", action="append", required=True, help="name=local adapter dir; repeatable")
    evaluate.add_argument("--samples", type=int, default=3, help="episodes per task")
    evaluate.add_argument("--workers", type=int, default=8, help="concurrent episodes per model")
    quantize = commands.add_parser("quantize", help="build 2-bit GGUFs of the round-3 model and folded checkpoints")
    quantize.add_argument("--checkpoint", action="append", required=True, help="name=local adapter dir; repeatable")
    quantize.add_argument("--calibration", type=Path, required=True, help="local Bro trajectories JSONL, train tasks")
    quantize.add_argument("--reference-repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    quantize.add_argument("--reference-quant", default="UD-Q2_K_XL")
    quantize.add_argument("--llama-tag", default="b12977", help="the llama.cpp release the earlier builds used")
    quantize.add_argument("--cuda-arch", default="90")
    status = commands.add_parser("status", help="GPU memory, exit code and the end of the run log")
    status.add_argument("--lines", type=int, default=30)
    fetch = commands.add_parser("fetch", help="copy the run directories and logs off the pod")
    fetch.add_argument("--to", type=Path, required=True)
    commands.add_parser("down", help="terminate the pod")
    watch = commands.add_parser("watch", help="fetch and terminate when the run ends or stalls")
    watch.add_argument("--fetch-to", type=Path, required=True)
    watch.add_argument("--stall-minutes", type=int, default=40)
    watch.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    {
        "up": command_up, "bootstrap": command_bootstrap, "run": command_run, "status": command_status,
        "fetch": command_fetch, "down": command_down, "watch": command_watch, "evaluate": command_evaluate,
        "quantize": command_quantize,
    }[args.command](args)  # fmt: skip


if __name__ == "__main__":
    main()
