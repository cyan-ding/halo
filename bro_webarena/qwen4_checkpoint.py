"""Prepares Qwen/Qwen4-35B-A3B for a Halo image whose transformers predates the `qwen4_moe` classes.

The release is the `qwen4_exp` architecture (Qwen3.8-Flash-Next's) under new names: transformers 5.26 defines every
`Qwen4Moe*` class as an unchanged subclass of its `Qwen4Exp*` one, and the weights carry the same tensor names. So
the prepared directory links the release's files, relabels `config.json` to the `qwen4_exp` names, and puts the
release's stock-tokenizer files (`tokenizer-compat/`) in place of the tiktoken tokenizer, which needs remote code.

    python bro_webarena/qwen4_checkpoint.py <snapshot directory of the release> <output directory>
"""

import argparse
import json
import os
import shutil
from pathlib import Path

RELEASE = "Qwen/Qwen4-35B-A3B"
# The release's name for each model type and class, and the name transformers 5.24 knows the same one by.
MODEL_TYPES = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
}
ARCHITECTURES = {"Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration"}
COMPAT_TOKENIZER_DIR = "tokenizer-compat"
# The release's own tokenizer: remote code over tiktoken, replaced by the files of COMPAT_TOKENIZER_DIR.
REMOTE_TOKENIZER_FILES = ("tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model")


def relabel_config(config: dict, names: dict[str, str], architectures: dict[str, str]) -> dict:
    """Return `config` with its model types and architectures renamed, at the top level and in each sub-config.

    Raises `ValueError` on a name outside the maps: a config of another family must not be relabelled into this one.
    """

    def rename(value: str, table: dict[str, str], what: str) -> str:
        if value not in table:
            raise ValueError(f"{what} {value!r} is not one of {sorted(table)}: this is not a config to relabel")
        return table[value]

    relabelled = dict(config)
    relabelled["model_type"] = rename(config["model_type"], names, "model_type")
    relabelled["architectures"] = [rename(name, architectures, "architecture") for name in config["architectures"]]
    for key in ("text_config", "vision_config"):
        relabelled[key] = {**config[key], "model_type": rename(config[key]["model_type"], names, f"{key}.model_type")}
    return relabelled


def to_qwen4_exp(config: dict) -> dict:
    """Return the release's config under the `qwen4_exp` names."""
    return relabel_config(config, MODEL_TYPES, ARCHITECTURES)


def to_release(config: dict) -> dict:
    """Return a `qwen4_exp`-named config of this model under the release's own names, for an export."""
    return relabel_config(
        config, {new: old for old, new in MODEL_TYPES.items()}, {new: old for old, new in ARCHITECTURES.items()}
    )


def prepare_checkpoint(source: Path, output: Path) -> None:
    """Fill `output` (which must not exist) from the release snapshot at `source`.

    Every file but the config and the tokenizer is a symlink to the snapshot's, so the weights are not copied.
    """
    compat = source / COMPAT_TOKENIZER_DIR
    if not compat.is_dir():
        raise FileNotFoundError(f"{source} holds no {COMPAT_TOKENIZER_DIR}/: it is not a snapshot of {RELEASE}")
    config = to_qwen4_exp(json.loads((source / "config.json").read_text()))
    output.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.name != "config.json" and path.name not in REMOTE_TOKENIZER_FILES:
            os.symlink(path.resolve(), output / path.name)
    for path in sorted(compat.iterdir()):
        shutil.copyfile(path, output / path.name)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help=f"snapshot directory of {RELEASE}")
    parser.add_argument("output", type=Path, help="directory to create")
    args = parser.parse_args()
    prepare_checkpoint(args.source, args.output)


if __name__ == "__main__":
    main()
