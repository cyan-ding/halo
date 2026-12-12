"""What a site host runs, whatever machine it runs on: the site images, Bro's checkout, the worker, and the bash
that starts each of them."""

import shlex

BRO_REPOSITORY = "https://github.com/cyan-ding/bro.git"
BRO_COMMIT = "27b0e12d2cd3cf9d498c43f2475d56ccf735d3bc"
WORKER_PORT = 8010
# Each site: its image, and the host ports of its web server and its control service.
SITES = {
    "shopping_admin": ("am1n3e/webarena-verified-shopping_admin", 7780, 7781),
    "shopping": ("am1n3e/webarena-verified-shopping", 7770, 7771),
    "reddit": ("am1n3e/webarena-verified-reddit", 9999, 9998),
}
PYTHON_PACKAGES = ("webarena-verified", "patchright", "fastapi", "uvicorn", "litellm", "openai", "pydantic")


def sites_script(docker: str = "docker") -> str:
    """Bash that re-creates every site container and waits until each control service reports healthy.

    Re-creating a container from its image is the reset: every episode after it sees the sites' starting state.
    """
    lines = ["set -euo pipefail"]
    for name, (image, web_port, control_port) in SITES.items():
        lines += [
            f"{docker} rm -f {name} >/dev/null 2>&1 || true",
            f"{docker} run -d --name {name} -p {web_port}:80 -p {control_port}:8877 {image} >/dev/null",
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


def worker_install_script(venv: str, bro_dir: str, docker: str = "docker", root: str = "") -> str:
    """Bash that pulls the site images and installs the worker's Python, Chromium and Bro's pinned checkout.

    `root` prefixes the one command that installs system packages (`sudo` where the shell is not root).
    """
    pulls = "\n".join(f"{docker} pull -q {image} &" for image, _, _ in SITES.values())
    packages = " ".join(shlex.quote(package) for package in PYTHON_PACKAGES)
    return f"""set -euo pipefail
{pulls}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x {venv}/bin/python ] || uv venv --python 3.12 {venv}
uv pip install --python {venv}/bin/python {packages}
{root} {venv}/bin/patchright install-deps chromium >/dev/null
{venv}/bin/patchright install chromium
[ -d {bro_dir} ] || git clone -q {BRO_REPOSITORY} {bro_dir}
git -C {bro_dir} fetch -q && git -C {bro_dir} checkout -q {BRO_COMMIT}
wait
"""


def worker_start_script(venv: str, bro_dir: str, app_dir: str, log: str) -> str:
    """Bash that (re)starts the worker on 127.0.0.1:WORKER_PORT from `app_dir`, the directory holding
    `bro_webarena/`, and waits two minutes at most for its health check."""
    return f"""set -euo pipefail
pkill -f "uvicorn bro_webarena.worker" || true
cd {app_dir}
PYTHONPATH={bro_dir}:{app_dir} setsid nohup {venv}/bin/uvicorn bro_webarena.worker:build_app --factory \\
    --host 127.0.0.1 --port {WORKER_PORT} > {log} 2>&1 < /dev/null &
for _ in $(seq 60); do
  curl -sf -m 5 http://127.0.0.1:{WORKER_PORT}/health >/dev/null && echo "worker healthy" && exit 0
  sleep 2
done
echo "the worker did not answer in two minutes:"; tail -20 {log}; exit 1
"""
