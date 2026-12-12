"""Builds a merged Qwen4 checkpoint from the release and a chain of LoRA adapters, writing only the tensors they change.

    python bro_webarena/fold_adapters.py <release snapshot> <output dir> <adapter dir> [<adapter dir> ...]

Adapters fold in the order given, each onto the result of the last, as GRPO's adapter folds onto the merged round-3
model. The output's index points every other tensor at the release's own shards, linked in, so the directory costs
the changed tensors' size. A linear layer folds as PEFT does, `W + (alpha / r) * B @ A`; Halo's grouped expert adapters
act on the runtime bank `[E, in, out]`, so their per-expert `A @ B` is transposed onto the release's `[E, out, in]`.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bro_webarena.qwen4_checkpoint import to_qwen4_exp

# Sorts after the release's numbered shards: llama.cpp's converter reads the shards in name order and keeps the last
# copy of a tensor it meets, so the folded tensors stand in for the release's.
FOLDED_SHARD = "model-folded.safetensors"
_ADAPTER_PREFIX = "base_model.model."


def read_adapter(adapter: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """`{base weight name: (A, B, scaling)}` of a saved adapter; raises on a DoRA, rsLoRA or biased one."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("use_dora") or config.get("use_rslora") or config.get("lora_bias") or config.get("alpha_pattern"):
        raise ValueError(f"{adapter} is not a plain LoRA, which is all this fold implements")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as tensors:
        keys = tensors.keys()
        for key in keys:
            name = key.removeprefix(_ADAPTER_PREFIX)
            if name.endswith(".weight"):
                module, half, _ = name.rsplit(".", 2)
                pairs.setdefault(f"{module}.weight", {})[half] = tensors.get_tensor(key)
            else:
                # A grouped expert adapter names the release's own bank: `...experts.gate_up_proj.lora_A`.
                bank, half = name.rsplit(".", 1)
                pairs.setdefault(bank, {})[half] = tensors.get_tensor(key)
    expert = config.get("ep_expert_lora") or {}
    if expert.get("use_rslora"):
        raise ValueError(f"{adapter} has rsLoRA expert adapters, which this fold does not implement")
    scaling = config["lora_alpha"] / config["r"]
    expert_scaling = expert["lora_alpha"] / expert["r"] if expert else scaling
    return {
        name: (pair["lora_A"], pair["lora_B"], expert_scaling if pair["lora_A"].dim() == 3 else scaling)
        for name, pair in pairs.items()
    }


def fold(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    """Raises when the delta's shape is not the weight's."""
    if a.dim() == 3:
        delta = (torch.bmm(a.float(), b.float()) * scaling).transpose(1, 2).to(b.dtype)
    else:
        delta = ((b.float() @ a.float()) * scaling).to(b.dtype)
    if delta.shape != weight.shape:
        raise ValueError(
            f"an adapter delta of shape {tuple(delta.shape)} does not fit a weight of {tuple(weight.shape)}"
        )
    return (weight.float() + delta.float()).to(weight.dtype)


def fold_adapters(release: Path, output: Path, adapters: list[Path]) -> int:
    """Write the folded checkpoint to `output`; return how many tensors changed. Raises on a name not in the release."""
    index = json.loads((release / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    chain = [read_adapter(adapter) for adapter in adapters]
    names = sorted({name for pairs in chain for name in pairs})
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise ValueError(f"{len(missing)} adapter targets are not release tensors, the first {missing[0]}")
    folded = {}
    for name in names:
        with safe_open(release / weight_map[name], "pt") as shard:
            weight = shard.get_tensor(name)
        for pairs in chain:
            if name in pairs:
                weight = fold(weight, *pairs[name])
        folded[name] = weight.contiguous()
    output.mkdir(parents=True, exist_ok=True)
    save_file(folded, output / FOLDED_SHARD, metadata={"format": "pt"})
    for shard in sorted(set(weight_map.values())):
        link = output / shard
        if not link.exists():
            link.symlink_to((release / shard).resolve())
    index["weight_map"] = {name: FOLDED_SHARD if name in folded else shard for name, shard in weight_map.items()}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    config = to_qwen4_exp(json.loads((release / "config.json").read_text()))
    (output / "config.json").write_text(json.dumps(config, indent=2))
    return len(folded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release", type=Path, help="snapshot directory of the Qwen4 release")
    parser.add_argument("output", type=Path, help="directory to write the folded checkpoint to")
    parser.add_argument("adapters", type=Path, nargs="+", help="adapter directories, folded in this order")
    args = parser.parse_args()
    count = fold_adapters(args.release, args.output, args.adapters)
    sys.stdout.write(f"folded {count} tensors into {args.output / FOLDED_SHARD}\n")


if __name__ == "__main__":
    main()
