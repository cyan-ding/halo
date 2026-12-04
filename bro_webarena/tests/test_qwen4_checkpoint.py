"""The prepared Qwen4 checkpoint carries the `qwen4_exp` names and the stock tokenizer, and links the weights."""

import json

import pytest
from bro_webarena.qwen4_checkpoint import prepare_checkpoint, to_qwen4_exp, to_release, to_stock_processor

RELEASE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "image_token_id": 248056,
    "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048, "num_experts": 256},
    "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27},
}


def test_every_name_is_relabelled_and_nothing_else_changes():
    assert to_qwen4_exp(RELEASE_CONFIG) == {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "image_token_id": 248056,
        "text_config": {"model_type": "qwen4_exp_text", "hidden_size": 2048, "num_experts": 256},
        "vision_config": {"model_type": "qwen4_exp_vision", "depth": 27},
    }
    assert RELEASE_CONFIG["model_type"] == "qwen4_moe"


def test_an_export_gets_the_releases_names_back():
    assert to_release(to_qwen4_exp(RELEASE_CONFIG)) == RELEASE_CONFIG


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "qwen3_5_moe"},
        {"architectures": ["Qwen4ForConditionalGeneration"]},
        {"text_config": {"model_type": "qwen4_text"}},
    ],
)
def test_another_familys_config_is_refused(change):
    with pytest.raises(ValueError, match="not a config to relabel"):
        to_qwen4_exp({**RELEASE_CONFIG, **change})


def test_a_config_already_relabelled_is_refused():
    with pytest.raises(ValueError, match="not a config to relabel"):
        to_qwen4_exp(to_qwen4_exp(RELEASE_CONFIG))


PREPROCESSOR = {
    "patch_size": 16,
    "processor_class": "Qwen4VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"},
}


def test_a_preprocessor_config_names_the_stock_processor_and_no_remote_code():
    assert to_stock_processor(PREPROCESSOR) == {
        "patch_size": 16,
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }
    with pytest.raises(ValueError, match="processor_class"):
        to_stock_processor({**PREPROCESSOR, "processor_class": "Qwen3VLProcessor"})


def _snapshot(tmp_path):
    source = tmp_path / "snapshot"
    (source / "tokenizer-compat").mkdir(parents=True)
    (source / "config.json").write_text(json.dumps(RELEASE_CONFIG))
    (source / "model-00001-of-00033.safetensors").write_bytes(b"weights")
    (source / "generation_config.json").write_text("{}")
    (source / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4Tokenizer"}')
    (source / "tokenization_qwen4.py").write_text("raise ImportError")
    (source / "processing_qwen4.py").write_text("raise ImportError")
    (source / "processor_config.json").write_text('{"processor_class": "Qwen4VLProcessor"}')
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (source / name).write_text(json.dumps(PREPROCESSOR))
    (source / "tokenizer-compat" / "tokenizer_config.json").write_text('{"tokenizer_class": "TokenizersBackend"}')
    (source / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    return source


def test_the_prepared_directory_links_weights_and_swaps_the_tokenizer(tmp_path):
    source, output = _snapshot(tmp_path), tmp_path / "prepared"
    prepare_checkpoint(source, output)
    assert json.loads((output / "config.json").read_text())["model_type"] == "qwen4_exp"
    weights = output / "model-00001-of-00033.safetensors"
    assert weights.is_symlink() and weights.read_bytes() == b"weights"
    assert json.loads((output / "tokenizer_config.json").read_text()) == {"tokenizer_class": "TokenizersBackend"}
    assert "auto_map" not in json.loads((output / "video_preprocessor_config.json").read_text())
    assert sorted(path.name for path in output.iterdir()) == [
        "config.json",
        "generation_config.json",
        "model-00001-of-00033.safetensors",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
    ]
    assert json.loads((source / "config.json").read_text()) == RELEASE_CONFIG


def test_a_directory_that_is_not_the_release_is_refused(tmp_path):
    (tmp_path / "other").mkdir()
    with pytest.raises(FileNotFoundError, match="tokenizer-compat"):
        prepare_checkpoint(tmp_path / "other", tmp_path / "prepared")
