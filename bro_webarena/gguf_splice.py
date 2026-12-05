"""Builds a tuned GGUF from the base model's build by replacing the tensors training changed.

    python bro_webarena/gguf_splice.py <base.gguf> <delta.gguf> <output.gguf>

`delta.gguf` comes from bro_webarena/gguf_delta.py. Every other tensor and all metadata are the base file's, byte
for byte, so the two builds differ only where the adapter changed the weights. Needs llama.cpp's gguf package.
"""

import argparse
from pathlib import Path

import gguf


def splice(base: Path, delta: Path, output: Path) -> int:
    """Write `base` to `output` with each tensor of `delta` in place of its namesake; return how many were replaced.

    Raises `ValueError` when a delta tensor is not in the base file, or differs from its namesake in type or shape.
    """
    source = gguf.GGUFReader(base)
    replacements = {tensor.name: tensor for tensor in gguf.GGUFReader(delta).tensors}
    originals = {tensor.name: tensor for tensor in source.tensors}
    for name, tensor in replacements.items():
        if name not in originals:
            raise ValueError(f"{name} is in {delta} and not in {base}: the delta was built for another model")
        original = originals[name]
        if tensor.tensor_type != original.tensor_type or tensor.data.shape != original.data.shape:
            raise ValueError(
                f"{name} is {tensor.tensor_type.name} {tensor.data.shape} in the delta and "
                f"{original.tensor_type.name} {original.data.shape} in the base build"
            )
    architecture = source.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = gguf.GGUFWriter(output, arch=architecture, endianess=source.endianess)
    for field in source.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        item_kind = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=item_kind)
    tensors = [replacements.get(tensor.name, tensor) for tensor in source.tensors]
    for tensor in tensors:
        writer.add_tensor_info(
            tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in tensors:
        writer.write_tensor_data(tensor.data)
    writer.close()
    return len(replacements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="the base model's GGUF file that holds the tensors to replace")
    parser.add_argument("delta", type=Path, help="GGUF of the tensors training changed")
    parser.add_argument("output", type=Path, help="GGUF file to write")
    args = parser.parse_args()
    splice(args.base, args.delta, args.output)


if __name__ == "__main__":
    main()
