from dataclasses import asdict, replace
import torch
import pytest
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.ops import TextRotary, apply_rotary, RMSNorm, reference_delta


def test_config_nested_text_and_layer_mapping(tiny_config):
    raw = asdict(tiny_config)
    raw["model_type"] = "qwen3_5_text"
    raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000000,
                               "partial_rotary_factor": 0.5}
    parsed = Qwen35Config.from_dict({"text_config": raw})
    assert parsed.attention_layers == (3,)
    assert parsed.gdn_layers == (0, 1, 2)
    raw["rope_parameters"]["rope_type"] = "dynamic"
    with pytest.raises(ValueError, match="default text RoPE"):
        Qwen35Config.from_dict({"text_config": raw})


def test_partial_rope_preserves_nonrotary_dimensions(tiny_config):
    rope = TextRotary(tiny_config)
    x = torch.randn(3, 2, tiny_config.head_dim)
    cos, sin = rope(torch.arange(3), x.dtype)
    y = apply_rotary(x, cos, sin)
    torch.testing.assert_close(y[0], x[0])
    torch.testing.assert_close(y[..., tiny_config.rotary_dim:], x[..., tiny_config.rotary_dim:], rtol=0, atol=0)


def test_norm_gain_conventions():
    norm = RMSNorm(4, 1e-6)
    gate_norm = RMSNorm(4, 1e-6, gated=True)
    assert norm.weight.count_nonzero() == 0
    assert torch.equal(gate_norm.weight, torch.ones(4))
    x = torch.tensor([[1., 2., 3., 4.]])
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x), expected)
    torch.testing.assert_close(gate_norm(x, torch.zeros_like(x)), torch.zeros_like(x))


def test_delta_state_reference_chunk_continuation():
    torch.manual_seed(5)
    q, k = torch.randn(1, 3, 2, 4), torch.randn(1, 3, 2, 4)
    v = torch.randn(1, 3, 2, 5)
    g = -torch.rand(1, 3, 2)
    beta = torch.rand(1, 3, 2)
    initial = torch.zeros(1, 2, 4, 5)
    whole, end = reference_delta(q, k, v, g, beta, initial)
    a, mid = reference_delta(q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1], initial)
    b, last = reference_delta(q[:, 1:], k[:, 1:], v[:, 1:], g[:, 1:], beta[:, 1:], mid)
    torch.testing.assert_close(torch.cat((a, b), 1), whole, rtol=0, atol=0)
    torch.testing.assert_close(last, end, rtol=0, atol=0)
    assert initial.count_nonzero() == 0
