"""Registers the `cpu` marker Halo's test tiers select on, which the repo's strict-marker setting requires."""


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu: runs without a GPU, in the Halo image")
