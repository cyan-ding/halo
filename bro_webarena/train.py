"""Environmental GRPO on the `bro_webarena` environment: `torchrun --nproc_per_node=N bro_webarena/train.py <config>`.

Halo's training script, launched from here so the environment is registered in the process that resolves it.
"""

from scripts.training.grpo.environmental import main

import bro_webarena.environment  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown

if __name__ == "__main__":
    with_distributed_teardown(main)()
