"""Environmental GRPO on the `bro_webarena` environment: `torchrun --nproc_per_node=N bro_webarena/train.py <config>`.

Halo's training script, launched from here so the environment is registered in the process that resolves it. With
`--opd_hints=<jsonl>` the run is on-policy self-distillation instead: the same rollouts, trained toward the policy's
own distribution given each task's hint, at `--opd_beta`.
"""

import argparse
import sys
from pathlib import Path

import scripts.training.grpo.environmental as halo_script

import bro_webarena.environment  # noqa: F401
from bro_webarena.opd_trainer import build_trainer_class
from halo.entrypoints.script import with_distributed_teardown


def take_distillation_arguments() -> argparse.Namespace:
    """Parse this launcher's own flags and leave Halo's script the rest of the command line."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--opd_hints", type=Path)
    parser.add_argument("--opd_beta", type=float, default=1.0)
    arguments, sys.argv[1:] = parser.parse_known_args(sys.argv[1:])
    return arguments


if __name__ == "__main__":
    distillation = take_distillation_arguments()
    if distillation.opd_hints is not None:
        # The script looks its trainer class up by this name when it runs.
        halo_script.DistributedAsyncEnvironmentalGRPOTrainer = build_trainer_class(
            distillation.opd_hints, distillation.opd_beta
        )
    with_distributed_teardown(halo_script.main)()
