"""Quantizes a merged Qwen4 checkpoint whole, with a reference GGUF's per-tensor types and an importance matrix.

    python bro_webarena/gguf_quantize.py <merged checkpoint> <release snapshot> <reference.gguf> [<reference shard> ...] \
        --calibration <trajectories.jsonl> --output <model.gguf> --llama-cpp /opt/llama.cpp --work <scratch dir>

For a checkpoint whose experts changed, where a delta would be most of the model. Each tensor takes the type the
reference build (Unsloth's UD-Q2_K_XL) stores it in, and the quantization is weighted by an importance matrix computed
on the model itself over Bro planner turns rendered with the chat template. Needs llama.cpp built with llama-quantize
and llama-imatrix, its gguf package, and transformers for the chat template.
"""

import argparse
import json
import random
import re
import subprocess
from pathlib import Path

import gguf
from transformers import AutoTokenizer

from bro_webarena.gguf_delta import convert_to_bf16
from bro_webarena.prompts import SYSTEM_PROMPT
from bro_webarena.qwen4_checkpoint import COMPAT_TOKENIZER_DIR

# Type of a tensor the reference does not hold, such as the MTP block: high enough not to matter, and small.
UNMATCHED_TYPE = "Q8_0"
# Types llama-quantize converts without the importance matrix, which can be shaped unlike the tensor (a conv kernel).
UNQUANTIZED_TYPES = frozenset({"F32", "F16", "BF16"})


def reference_types(shards: list[Path]) -> dict[str, str]:
    """`{tensor name: quantization type}` over every shard of the reference build."""
    return {tensor.name: tensor.tensor_type.name for shard in shards for tensor in gguf.GGUFReader(shard).tensors}


def write_calibration(trajectories: Path, release: Path, output: Path, max_chars: int, seed: int) -> int:
    """Render shuffled planner turns as chat-templated text up to `max_chars`; return how many turns it wrote."""
    tokenizer = AutoTokenizer.from_pretrained(release / COMPAT_TOKENIZER_DIR)
    turns = [turn for line in trajectories.open() for turn in json.loads(line)["turns"] if turn.get("reply")]
    random.Random(seed).shuffle(turns)
    written, size = 0, 0
    with output.open("w") as text:
        for turn in turns:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": turn["prompt"]},
                {"role": "assistant", "content": turn["reply"]},
            ]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False)
            text.write(rendered)
            written, size = written + 1, size + len(rendered)
            if size >= max_chars:
                break
    return written


def verify_types(quantized: Path, expected: dict[str, str]) -> None:
    """Raises when a tensor the reference holds is missing or stored in another type than the reference's."""
    actual = {tensor.name: tensor.tensor_type.name for tensor in gguf.GGUFReader(quantized).tensors}
    missing = sorted(set(expected) - set(actual))
    wrong = sorted(name for name in expected if name in actual and actual[name] != expected[name])
    if missing or wrong:
        raise RuntimeError(
            f"{len(missing)} reference tensors missing (first {missing[:3]}) and {len(wrong)} in another type "
            f"(first {[(name, actual[name], expected[name]) for name in wrong[:3]]})"
        )


def quantize_like(args: argparse.Namespace) -> None:
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    full, draft, imatrix = work / "bf16.gguf", work / "q8.gguf", work / "imatrix.gguf"
    calibration, types = work / "calibration.txt", work / "types.txt"
    bin_dir = args.llama_cpp / "build" / "bin"
    expected = reference_types(args.reference)
    # A rerun after a failed quantization reuses the conversion and the importance matrix it left in `work`.
    if not imatrix.exists():
        turns = write_calibration(args.calibration, args.release, calibration, args.calibration_chars, seed=0)
        print(f"calibration: {turns} planner turns, {calibration.stat().st_size} bytes", flush=True)
        convert_to_bf16(args.merged, args.release, work / "checkpoint", full, args.llama_cpp)
        # The importance matrix is computed on a Q8_0 copy, which fits one GPU where bf16 does not.
        subprocess.run([str(bin_dir / "llama-quantize"), str(full), str(draft), "Q8_0"], check=True)
        subprocess.run(
            [str(bin_dir / "llama-imatrix"), "-m", str(draft), "-f", str(calibration), "-o", str(imatrix),
             "-ngl", "99", "-c", "4096", "--chunks", str(args.chunks)],
            check=True,
        )  # fmt: skip
        draft.unlink()
    names = [tensor.name for tensor in gguf.GGUFReader(full).tensors]
    unmatched = [name for name in names if name not in expected]
    print(f"{len(names)} tensors; {len(unmatched)} not in the reference, kept at {UNMATCHED_TYPE}: {unmatched[:6]}")
    types.write_text("".join(f"^{re.escape(name)}$={expected[name]}\n" for name in names if name in expected))
    excluded = [arg for name in names if expected.get(name) in UNQUANTIZED_TYPES for arg in ("--exclude-weights", name)]
    partial = args.output.with_suffix(".partial")
    subprocess.run(
        [str(bin_dir / "llama-quantize"), "--imatrix", str(imatrix), *excluded, "--tensor-type-file", str(types),
         str(full), str(partial), UNMATCHED_TYPE],
        check=True,
    )  # fmt: skip
    verify_types(partial, expected)
    partial.rename(args.output)
    full.unlink()
    print(f"wrote {args.output}: {args.output.stat().st_size / 1e9:.2f} GB, every tensor in the reference's type")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("merged", type=Path, help="merged checkpoint directory")
    parser.add_argument("release", type=Path, help="snapshot directory of the Qwen4 release")
    parser.add_argument("reference", type=Path, nargs="+", help="every shard of the reference GGUF build")
    parser.add_argument("--calibration", type=Path, required=True, help="Bro trajectories JSONL with planner turns")
    parser.add_argument("--calibration-chars", type=int, default=600_000)
    parser.add_argument("--chunks", type=int, default=200, help="importance-matrix chunks of 4096 tokens at most")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="scratch directory for the bf16 and Q8_0 copies")
    quantize_like(parser.parse_args())


if __name__ == "__main__":
    main()
