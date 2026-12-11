"""What a site host runs, whatever machine it runs on: the site images, Bro's checkout and the worker's port."""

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
