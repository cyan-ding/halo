"""Writes the quantized tensors in which a merged Qwen4 checkpoint differs from the base model's GGUF build.

    python bro_webarena/gguf_delta.py <merged checkpoint> <release snapshot> <output.gguf> --llama-cpp /opt/llama.cpp

A LoRA on the attention and GatedDeltaNet projections changes only those tensors. This converts the merged
checkpoint with llama.cpp, quantizes the changed tensors to the types the base 2-bit build stores them in, and
writes just those, for bro_webarena/gguf_splice.py to put into the base build. Needs llama.cpp and its gguf package.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import gguf

from bro_webarena.qwen4_checkpoint import COMPAT_TOKENIZER_DIR, to_release

# GGUF names of the tensors the adapter's targets become, and the type the base 2-bit build stores each kind in.
CHANGED_TENSOR_TYPES = {
    "attn_q": "Q8_0",
    "attn_k": "Q8_0",
    "attn_v": "Q8_0",
    "attn_output": "Q8_0",
    "attn_qkv_gate": "Q5_K",
    "ssm_out": "Q8_0",
    "ssm_beta_alpha": "Q8_0",
}


def changed_tensors(names: list[str], num_layers: int) -> dict[str, str]:
    """Return the type of each tensor in `names` that an adapter on the decoder's projections changes.

    Blocks past the decoder's `num_layers` hold the MTP head, which the adapter leaves as it was.
    """
    decoder = tuple(f"blk.{layer}." for layer in range(num_layers))
    return {
        name: kind
        for name in names
        for part, kind in CHANGED_TENSOR_TYPES.items()
        if name.startswith(decoder) and name.endswith(f".{part}.weight")
    }


def convert_to_bf16(merged: Path, release: Path, layout: Path, output: Path, llama_cpp: Path) -> dict:
    """Convert a merged checkpoint to a bf16 GGUF at `output`; return the release-layout config it converted with.

    llama.cpp converts the release's layout: its model type names, and its stock tokenizer in a subdirectory, which
    `layout` assembles from links into `merged` and `release`.
    """
    layout.mkdir()
    for path in merged.iterdir():
        if path.suffix == ".safetensors" or path.name == "model.safetensors.index.json":
            (layout / path.name).symlink_to(path.resolve())
    config = to_release(json.loads((merged / "config.json").read_text()))
    (layout / "config.json").write_text(json.dumps(config))
    (layout / COMPAT_TOKENIZER_DIR).symlink_to((release / COMPAT_TOKENIZER_DIR).resolve())
    convert = [str(llama_cpp / "convert_hf_to_gguf.py"), str(layout), "--outtype", "bf16", "--outfile", str(output)]
    subprocess.run(["python", *convert], check=True)
    return config


def build_delta(merged: Path, release: Path, output: Path, llama_cpp: Path) -> None:
    """Convert `merged`, quantize its changed tensors and write them to `output`.

    Raises `RuntimeError` when llama.cpp stores a changed tensor in another type than the base build's.
    """
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        full, quantized, types = work / "bf16.gguf", work / "quantized.gguf", work / "types.txt"
        config = convert_to_bf16(merged, release, work / "checkpoint", full, llama_cpp)
        names = [tensor.name for tensor in gguf.GGUFReader(full).tensors]
        changed = changed_tensors(names, config["text_config"]["num_hidden_layers"])
        types.write_text("".join(f"{name}={kind}\n" for name, kind in changed.items()))
        quantize = llama_cpp / "build" / "bin" / "llama-quantize"
        subprocess.run(
            [str(quantize), "--tensor-type-file", str(types), str(full), str(quantized), "Q8_0"], check=True
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = gguf.GGUFWriter(output, arch="qwen4exp")
        for tensor in gguf.GGUFReader(quantized).tensors:
            if tensor.name in changed:
                if tensor.tensor_type.name != changed[tensor.name]:
                    raise RuntimeError(
                        f"llama.cpp stored {tensor.name} as {tensor.tensor_type.name}, not the base build's "
                        f"{changed[tensor.name]}: the splice would mix quantization types."
                    )
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("merged", type=Path, help="merged checkpoint directory")
    parser.add_argument("release", type=Path, help="snapshot directory of the Qwen4 release")
    parser.add_argument("output", type=Path, help="GGUF file to write")
    parser.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp checkout with llama-quantize built")
    args = parser.parse_args()
    build_delta(args.merged, args.release, args.output, args.llama_cpp)


if __name__ == "__main__":
    main()
