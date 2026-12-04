"""Runs the three WebArena-Verified sites and the worker in one Modal sandbox, and prints the worker's address.

    python bro_webarena/modal_host.py up --hours 6     # prints the sandbox id and the worker URL
    python bro_webarena/modal_host.py reset <sandbox>  # re-creates the site containers from their images
    python bro_webarena/modal_host.py down <sandbox>

The sandbox is a VM running Docker. The worker and its browser share it with the sites, which answer only on
the addresses their images were built for (`localhost` and their ports).
"""

import argparse
import sys
import time
from pathlib import Path

import modal

APP_NAME = "bro-webarena"
BRO_REPOSITORY = "https://github.com/cyan-ding/bro.git"
BRO_COMMIT = "27b0e12d2cd3cf9d498c43f2475d56ccf735d3bc"
WORKER_PORT = 8010
# Each site: its image, pinned by digest, and the host ports of its web server and its control service.
SITES = {
    "shopping_admin": ("am1n3e/webarena-verified-shopping_admin", 7780, 7781),
    "shopping": ("am1n3e/webarena-verified-shopping", 7770, 7771),
    "reddit": ("am1n3e/webarena-verified-reddit", 9999, 9998),
}
PYTHON_PACKAGES = ("webarena-verified", "patchright", "fastapi", "uvicorn", "litellm", "openai", "pydantic")


def build_image() -> modal.Image:
    """Docker for the sites; Python, Chromium, Bro and this package for the worker."""
    return (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .env({"DEBIAN_FRONTEND": "noninteractive", "PYTHONPATH": "/opt/bro:/opt/app"})
        .apt_install("docker.io", "curl", "git")
        .pip_install(*PYTHON_PACKAGES)
        .run_commands(
            "patchright install --with-deps chromium",
            f"git clone {BRO_REPOSITORY} /opt/bro && git -C /opt/bro checkout {BRO_COMMIT}",
        )
        .add_local_dir(Path(__file__).parent, "/opt/app/bro_webarena", ignore=["tests", "__pycache__"])
    )


def run(sandbox: modal.Sandbox, *command: str) -> str:
    """Run a command in the sandbox and return its output; raises with the command's stderr when it fails."""
    process = sandbox.exec(*command)
    output = process.stdout.read()
    error = process.stderr.read()
    if process.wait() != 0:
        raise RuntimeError(f"`{' '.join(command)}` failed in the sandbox: {error.strip() or output.strip()}")
    return output


def start_sites(sandbox: modal.Sandbox) -> None:
    """(Re-)create every site container from its image and wait until each control service reports healthy."""
    for name, (image, web_port, control_port) in SITES.items():
        sandbox.exec("docker", "rm", "-f", name).wait()
        run(
            sandbox, "docker", "run", "-d", "--name", name, "-p", f"{web_port}:80", "-p", f"{control_port}:8877", image
        )
    deadline = time.monotonic() + 600
    waiting = dict(SITES)
    while waiting:
        if time.monotonic() > deadline:
            raise RuntimeError(f"sites not healthy after 10 minutes: {sorted(waiting)}")
        for name, (_, _, control_port) in list(waiting.items()):
            status = sandbox.exec(
                "curl",
                "-s",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "-m",
                "10",
                f"http://localhost:{control_port}/status",
            )
            if status.stdout.read().strip() == "200":
                del waiting[name]
        time.sleep(5)


def up(hours: float) -> None:
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "dockerd",
        app=app,
        image=build_image(),
        runtime="vm",
        cpu=4.0,
        memory=16384,
        timeout=int(hours * 3600),
        encrypted_ports=[WORKER_PORT],
        readiness_probe=modal.Probe.with_exec("docker", "info", interval_ms=500),
    )
    sys.stdout.write(f"sandbox: {sandbox.object_id}\n")
    sys.stdout.flush()
    sandbox.wait_until_ready()
    for image, _, _ in SITES.values():
        run(sandbox, "docker", "pull", "-q", image)
    start_sites(sandbox)
    sandbox.exec(
        "sh",
        "-c",
        f"cd /opt/app && uvicorn bro_webarena.worker:build_app --factory --host 0.0.0.0 --port {WORKER_PORT}"
        " > /var/log/worker.log 2>&1 &",
    ).wait()
    sys.stdout.write(f"worker: {sandbox.tunnels()[WORKER_PORT].url}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("up").add_argument(
        "--hours", type=float, default=6.0, help="the sandbox's lifetime, at most 24"
    )
    for name in ("reset", "down"):
        commands.add_parser(name).add_argument("sandbox")
    args = parser.parse_args()
    if args.command == "up":
        up(args.hours)
    elif args.command == "reset":
        start_sites(modal.Sandbox.from_id(args.sandbox))
    else:
        modal.Sandbox.from_id(args.sandbox).terminate()


if __name__ == "__main__":
    main()
