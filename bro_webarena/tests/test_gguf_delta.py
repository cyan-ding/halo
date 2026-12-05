"""Only the decoder's adapted projections are requantized, each to the base build's type."""

import pytest

pytest.importorskip("gguf", reason="needs llama.cpp's gguf package")

from bro_webarena.gguf_delta import changed_tensors  # noqa: E402


def test_decoder_projections_change_and_experts_norms_and_the_mtp_block_do_not():
    names = [
        "blk.3.attn_q.weight",
        "blk.3.attn_q_norm.weight",
        "blk.3.ffn_gate_exps.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.39.attn_output.weight",
        "blk.40.attn_q.weight",
        "token_embd.weight",
    ]
    assert changed_tensors(names, num_layers=40) == {
        "blk.3.attn_q.weight": "Q8_0",
        "blk.0.attn_qkv_gate.weight": "Q5_K",
        "blk.0.ssm_beta_alpha.weight": "Q8_0",
        "blk.39.attn_output.weight": "Q8_0",
    }
