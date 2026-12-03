"""Where each WebArena site runs and the request header that signs the browser in to it."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    """One WebArena-Verified site: its URL placeholder in task files, its base URL and its login header."""

    name: str
    placeholder: str
    url: str
    login_header: str
    login: str


# The accounts are the benchmark's own fixtures, published in WebArena-Verified's environment docs.
_FIXTURES = (
    ("shopping", "http://localhost:7770", "X-M2-Customer-Auto-Login", "emma.lopez@gmail.com:Password.123"),
    ("shopping_admin", "http://localhost:7780/admin", "X-M2-Admin-Auto-Login", "admin:admin1234"),
    ("reddit", "http://localhost:9999", "X-Postmill-Auto-Login", "MarvelsGrantMan136:test1234"),
)


def load_sites() -> dict[str, Site]:
    """Return the sites by name, each base URL read from `BRO_WEBARENA_<NAME>_URL` when it is set."""
    return {
        name: Site(
            name=name,
            placeholder=f"__{name.upper()}__",
            url=os.environ.get(f"BRO_WEBARENA_{name.upper()}_URL", default_url).rstrip("/"),
            login_header=header,
            login=login,
        )
        for name, default_url, header, login in _FIXTURES
    }
