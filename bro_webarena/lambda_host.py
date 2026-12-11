"""Runs the three WebArena-Verified sites and the worker on a Lambda Cloud instance, reached over SSH.

    python -m bro_webarena.lambda_host up              # launches the cheapest fitting instance, prints its address
    python -m bro_webarena.lambda_host setup <host>    # sites, Chromium, Bro and the worker
    python -m bro_webarena.lambda_host reset <host>    # re-creates the site containers from their images
    python -m bro_webarena.lambda_host status <host>
    python -m bro_webarena.lambda_host down [<instance id>]

The worker listens on the instance's loopback only, beside the sites, which answer only on the addresses their
images were built for. A trainer reaches it through an SSH tunnel with the key at `KEY_PATH`; `setup` prints the
command. The API key is read from `LAMBDA_API_KEY`, or from the repository's `.env`.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bro_webarena.site_host import BRO_COMMIT, BRO_REPOSITORY, PYTHON_PACKAGES, SITES, WORKER_PORT

API = "https://cloud.lambda.ai/api/v1"
REPOSITORY = Path(__file__).resolve().parent.parent
KEY_PATH = Path.home() / ".ssh" / "bro_lambda"
KNOWN_HOSTS = Path.home() / ".ssh" / "bro_lambda_known_hosts"
KEY_NAME = "bro-site-host"
INSTANCE_NAME = "bro-site-host"
USER = "ubuntu"
# The two Magento sites and up to 32 Chromium contexts at once.
MIN_VCPUS = 16
MIN_MEMORY_GIB = 64
SSH_OPTIONS = (
    "-i", str(KEY_PATH), "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
    "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
)  # fmt: skip
VENV = "~/bro-venv"


def _api_key() -> str:
    key = os.environ.get("LAMBDA_API_KEY")
    env_file = REPOSITORY / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "LAMBDA_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("set LAMBDA_API_KEY, or put it in the repository's .env")
    return key


def _client() -> httpx.Client:
    return httpx.Client(base_url=API, auth=(_api_key(), ""), timeout=60)


def _call(client: httpx.Client, method: str, path: str, body: dict | None = None) -> dict:
    """The response's `data`; raises with Lambda's error message on a failed call."""
    response = client.request(method, path, json=body)
    if response.is_error:
        raise RuntimeError(f"{method} {path} failed with {response.status_code}: {response.text}")
    return response.json()["data"]


def _ensure_ssh_key(client: httpx.Client) -> None:
    """Create the local key pair if missing and register its public half with Lambda under `KEY_NAME`."""
    if not KEY_PATH.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", KEY_NAME, "-f", str(KEY_PATH)], check=True)
    public_key = KEY_PATH.with_suffix(".pub").read_text().strip()
    registered = {key["name"]: key["public_key"].strip() for key in _call(client, "GET", "/ssh-keys")}
    if KEY_NAME not in registered:
        _call(client, "POST", "/ssh-keys", {"name": KEY_NAME, "public_key": public_key})
    elif registered[KEY_NAME] != public_key:
        raise SystemExit(f"Lambda holds another key named {KEY_NAME}: delete it in the console, or remove {KEY_PATH}")


def _pick_instance_type(client: httpx.Client) -> tuple[str, str, float]:
    """(type, region, dollars an hour) of the cheapest type with capacity that has the vCPUs and memory a host needs."""
    fitting = []
    for name, entry in _call(client, "GET", "/instance-types").items():
        specs, regions = entry["instance_type"]["specs"], entry["regions_with_capacity_available"]
        if regions and specs["vcpus"] >= MIN_VCPUS and specs["memory_gib"] >= MIN_MEMORY_GIB:
            fitting.append((entry["instance_type"]["price_cents_per_hour"] / 100, name, regions[0]["name"]))
    if not fitting:
        raise SystemExit(f"no instance type with {MIN_VCPUS}+ vCPUs and {MIN_MEMORY_GIB}+ GiB has capacity now")
    price, name, region = min(fitting)
    return name, region, price


def _ssh(host: str, script: str, *, check: bool = True) -> subprocess.CompletedProcess:
    """Run `script` under bash on the host; its output streams to this terminal."""
    return subprocess.run(["ssh", *SSH_OPTIONS, f"{USER}@{host}", "bash -se"], input=script, text=True, check=check)


def _wait_for_ssh(host: str) -> None:
    deadline = time.monotonic() + 600
    while subprocess.run(["ssh", *SSH_OPTIONS, f"{USER}@{host}", "true"], capture_output=True).returncode != 0:
        if time.monotonic() > deadline:
            raise RuntimeError(f"no SSH answer from {host} after 10 minutes")
        time.sleep(10)


def up() -> None:
    with _client() as client:
        _ensure_ssh_key(client)
        instance_type, region, price = _pick_instance_type(client)
        sys.stdout.write(f"launching {instance_type} in {region} at ${price:.2f}/h\n")
        launched = _call(
            client,
            "POST",
            "/instance-operations/launch",
            {
                "region_name": region,
                "instance_type_name": instance_type,
                "ssh_key_names": [KEY_NAME],
                "name": INSTANCE_NAME,
                "quantity": 1,
            },
        )
        instance_id = launched["instance_ids"][0]
        sys.stdout.write(f"instance: {instance_id}\n")
        sys.stdout.flush()
        deadline = time.monotonic() + 20 * 60
        while True:
            instance = _call(client, "GET", f"/instances/{instance_id}")
            if instance["status"] == "active" and instance.get("ip"):
                break
            if instance["status"] in ("terminated", "unhealthy") or time.monotonic() > deadline:
                raise RuntimeError(f"instance {instance_id} is {instance['status']}, not active")
            time.sleep(15)
    _wait_for_ssh(instance["ip"])
    sys.stdout.write(f"host: {instance['ip']}\n")


def _sites_script() -> str:
    """Bash that re-creates every site container and waits until each control service reports healthy."""
    lines = ["set -euo pipefail"]
    for name, (image, web_port, control_port) in SITES.items():
        lines += [
            f"sudo docker rm -f {name} >/dev/null 2>&1 || true",
            f"sudo docker run -d --name {name} -p {web_port}:80 -p {control_port}:8877 {image} >/dev/null",
        ]
    ports = " ".join(str(control_port) for _, _, control_port in SITES.values())
    lines += [
        "deadline=$((SECONDS + 600))",
        f"for port in {ports}; do",
        '  until [ "$(curl -s -o /dev/null -w "%{http_code}" -m 10 http://localhost:$port/status)" = 200 ]; do',
        '    if [ $SECONDS -gt $deadline ]; then echo "site on control port $port not healthy after 10 minutes"; '
        "exit 1; fi",
        "    sleep 5",
        "  done",
        "done",
        'echo "sites healthy"',
    ]
    return "\n".join(lines) + "\n"


def setup(host: str) -> None:
    """Pull the sites, install the worker's Python, Chromium and Bro, copy this package over and start the worker."""
    pulls = "\n".join(f"sudo docker pull -q {image} &" for image, _, _ in SITES.values())
    packages = " ".join(shlex.quote(package) for package in PYTHON_PACKAGES)
    _ssh(
        host,
        f"""set -euo pipefail
{pulls}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x {VENV}/bin/python ] || uv venv --python 3.12 {VENV}
uv pip install --python {VENV}/bin/python {packages}
sudo {VENV}/bin/patchright install-deps chromium >/dev/null
{VENV}/bin/patchright install chromium
[ -d ~/bro ] || git clone -q {BRO_REPOSITORY} ~/bro
git -C ~/bro fetch -q && git -C ~/bro checkout -q {BRO_COMMIT}
mkdir -p ~/app
wait
""",
    )
    subprocess.run(
        [
            "rsync", "-a", "--delete", "--exclude", "tests", "--exclude", "__pycache__",
            "-e", shlex.join(["ssh", *SSH_OPTIONS]),
            f"{Path(__file__).parent}/", f"{USER}@{host}:app/bro_webarena/",
        ],
        check=True,
    )  # fmt: skip
    _ssh(host, _sites_script())
    _ssh(
        host,
        f"""set -euo pipefail
pkill -f "uvicorn bro_webarena.worker" || true
cd ~/app
PYTHONPATH=$HOME/bro:$HOME/app setsid nohup {VENV}/bin/uvicorn bro_webarena.worker:build_app --factory \\
    --host 127.0.0.1 --port {WORKER_PORT} > ~/worker.log 2>&1 < /dev/null &
for _ in $(seq 60); do
  curl -sf -m 5 http://127.0.0.1:{WORKER_PORT}/health >/dev/null && echo "worker healthy" && exit 0
  sleep 2
done
echo "the worker did not answer in two minutes:"; tail -20 ~/worker.log; exit 1
""",
    )
    sys.stdout.write(
        f"tunnel: ssh {shlex.join(SSH_OPTIONS)} -N -L {WORKER_PORT}:127.0.0.1:{WORKER_PORT} {USER}@{host}\n"
        f"worker: http://127.0.0.1:{WORKER_PORT}\n"
    )


def status(host: str) -> None:
    _ssh(
        host,
        f"""sudo docker ps --format '{{{{.Names}}}} {{{{.Status}}}}'
curl -s -m 5 http://127.0.0.1:{WORKER_PORT}/health; echo
tail -5 ~/worker.log
uptime
""",
        check=False,
    )


def down(instance_id: str | None) -> None:
    with _client() as client:
        if instance_id is None:
            ids = [i["id"] for i in _call(client, "GET", "/instances") if i.get("name") == INSTANCE_NAME]
        else:
            ids = [instance_id]
        if not ids:
            raise SystemExit(f"no running instance named {INSTANCE_NAME}")
        terminated = _call(client, "POST", "/instance-operations/terminate", {"instance_ids": ids})
        for instance in terminated["terminated_instances"]:
            sys.stdout.write(f"terminated {instance['id']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("up")
    for name in ("setup", "reset", "status"):
        commands.add_parser(name).add_argument("host")
    commands.add_parser("down").add_argument("instance_id", nargs="?")
    args = parser.parse_args()
    if args.command == "up":
        up()
    elif args.command == "setup":
        setup(args.host)
    elif args.command == "reset":
        _ssh(args.host, _sites_script())
    elif args.command == "status":
        status(args.host)
    else:
        down(args.instance_id)


if __name__ == "__main__":
    main()
