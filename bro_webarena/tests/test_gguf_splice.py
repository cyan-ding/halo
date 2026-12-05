"""A splice replaces the delta's tensors and leaves every other tensor and the metadata as the base file's."""

import pytest

gguf = pytest.importorskip("gguf", reason="needs llama.cpp's gguf package")
np = pytest.importorskip("numpy")

from bro_webarena.gguf_splice import splice  # noqa: E402


def _write(path, tensors, metadata=None):
    writer = gguf.GGUFWriter(path, arch="qwen4exp")
    for key, value in (metadata or {}).items():
        writer.add_string(key, value)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _read(path):
    reader = gguf.GGUFReader(path)
    return reader, {tensor.name: np.array(tensor.data) for tensor in reader.tensors}


@pytest.fixture
def base(tmp_path):
    tensors = {
        "blk.0.attn_q.weight": np.ones((4, 8), dtype=np.float32),
        "blk.0.ffn_gate_exps.weight": np.full((2, 4, 8), 3.0, dtype=np.float32),
        "blk.1.attn_q.weight": np.full((4, 8), 5.0, dtype=np.float32),
    }
    _write(tmp_path / "base.gguf", tensors, {"general.quantized_by": "Unsloth"})
    return tmp_path / "base.gguf"


def test_delta_tensors_replace_their_namesakes_and_the_rest_is_unchanged(tmp_path, base):
    _write(tmp_path / "delta.gguf", {"blk.1.attn_q.weight": np.full((4, 8), 7.0, dtype=np.float32)})
    assert splice(base, tmp_path / "delta.gguf", tmp_path / "out.gguf") == 1
    reader, tensors = _read(tmp_path / "out.gguf")
    _, original = _read(base)
    assert list(tensors) == list(original)
    assert (tensors["blk.1.attn_q.weight"] == 7.0).all()
    for name in ("blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight"):
        assert (tensors[name] == original[name]).all()
    assert reader.get_field("general.quantized_by").contents() == "Unsloth"
    assert reader.get_field("general.architecture").contents() == "qwen4exp"


def test_a_tensor_the_base_lacks_or_stores_differently_is_refused(tmp_path, base):
    _write(tmp_path / "foreign.gguf", {"blk.9.attn_q.weight": np.ones((4, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="not in"):
        splice(base, tmp_path / "foreign.gguf", tmp_path / "out.gguf")
    _write(tmp_path / "reshaped.gguf", {"blk.1.attn_q.weight": np.ones((2, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="in the base build"):
        splice(base, tmp_path / "reshaped.gguf", tmp_path / "out.gguf")
    _write(tmp_path / "retyped.gguf", {"blk.1.attn_q.weight": np.ones((4, 8), dtype=np.float16)})
    with pytest.raises(ValueError, match="in the base build"):
        splice(base, tmp_path / "retyped.gguf", tmp_path / "out.gguf")
