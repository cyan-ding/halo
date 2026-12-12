"""Folding adapters into the release writes only the changed tensors, in order, and indexes the rest to the release."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bro_webarena.fold_adapters import FOLDED_SHARD, fold_adapters

pytestmark = pytest.mark.cpu

TARGET = "model.language_model.layers.0.self_attn.q_proj.weight"
OTHER = "model.language_model.layers.0.mlp.gate.weight"


def write_release(path, weights):
    path.mkdir()
    save_file(weights, path / "model-00001-of-00001.safetensors")
    index = {"metadata": {}, "weight_map": dict.fromkeys(weights, "model-00001-of-00001.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = {
        "model_type": "qwen4_moe",
        "architectures": [],
        "text_config": {"model_type": "qwen4_moe_text"},
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (path / "config.json").write_text(json.dumps(config))


def write_adapter(path, a, b, alpha, r):
    path.mkdir()
    module = "base_model.model." + TARGET.removesuffix(".weight")
    save_file({f"{module}.lora_A.weight": a, f"{module}.lora_B.weight": b}, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"lora_alpha": alpha, "r": r}))


def test_folds_each_adapter_in_order_and_links_the_rest(tmp_path):
    torch.manual_seed(0)
    weight = torch.randn(8, 6).to(torch.bfloat16)
    write_release(tmp_path / "release", {TARGET: weight, OTHER: torch.ones(3, 6, dtype=torch.bfloat16)})
    first = (torch.randn(2, 6), torch.randn(8, 2))
    second = (torch.randn(2, 6), torch.randn(8, 2))
    write_adapter(tmp_path / "first", *first, alpha=4, r=2)
    write_adapter(tmp_path / "second", *second, alpha=2, r=2)

    count = fold_adapters(tmp_path / "release", tmp_path / "out", [tmp_path / "first", tmp_path / "second"])

    after_first = (weight.float() + 2 * first[1] @ first[0]).to(torch.bfloat16)
    expected = (after_first.float() + 1 * second[1] @ second[0]).to(torch.bfloat16)
    with safe_open(tmp_path / "out" / FOLDED_SHARD, "pt") as shard:
        assert list(shard.keys()) == [TARGET]
        assert torch.equal(shard.get_tensor(TARGET), expected)
    weight_map = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())["weight_map"]
    assert weight_map == {TARGET: FOLDED_SHARD, OTHER: "model-00001-of-00001.safetensors"}
    assert (tmp_path / "out" / "model-00001-of-00001.safetensors").is_symlink()
    assert count == 1


def test_refuses_a_target_the_release_lacks(tmp_path):
    write_release(tmp_path / "release", {OTHER: torch.ones(3, 6, dtype=torch.bfloat16)})
    write_adapter(tmp_path / "adapter", torch.zeros(2, 6), torch.zeros(8, 2), alpha=4, r=2)
    with pytest.raises(ValueError, match="not release tensors"):
        fold_adapters(tmp_path / "release", tmp_path / "out", [tmp_path / "adapter"])


def test_an_expert_adapter_folds_to_the_runtime_lora_forward(tmp_path):
    torch.manual_seed(0)
    bank = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    experts, hidden, out, rank = 3, 8, 6, 2
    runtime = torch.randn(experts, hidden, out)
    write_release(tmp_path / "release", {bank: runtime.transpose(1, 2).contiguous().to(torch.bfloat16)})
    a, b = torch.randn(experts, hidden, rank), torch.randn(experts, rank, out)
    (tmp_path / "adapter").mkdir()
    save_file(
        {f"base_model.model.{bank}.lora_A": a, f"base_model.model.{bank}.lora_B": b},
        tmp_path / "adapter" / "adapter_model.safetensors",
    )
    config = {"lora_alpha": 32, "r": 16, "ep_expert_lora": {"r": rank, "lora_alpha": 3 * rank}}
    (tmp_path / "adapter" / "adapter_config.json").write_text(json.dumps(config))

    fold_adapters(tmp_path / "release", tmp_path / "out", [tmp_path / "adapter"])

    x = torch.randn(experts, 4, hidden)
    lora_forward = torch.bmm(x, runtime.to(torch.bfloat16).float()) + 3 * torch.bmm(torch.bmm(x, a), b)
    with safe_open(tmp_path / "out" / FOLDED_SHARD, "pt") as shard:
        folded = shard.get_tensor(bank).float().transpose(1, 2)
    torch.testing.assert_close(torch.bmm(x, folded), lora_forward, rtol=0.02, atol=0.15)
