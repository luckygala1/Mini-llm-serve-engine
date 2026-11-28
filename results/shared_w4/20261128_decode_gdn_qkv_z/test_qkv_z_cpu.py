"""Run the candidate's real buffer and routing code with CPU kernel doubles."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear

FIELDS = ("qweight", "scale", "minimum")


def sample_values(packed, scale, minimum, x):
    return packed[:, 0].float() * scale[:, 0].float() + minimum[:, 0].float() + x[0].float()


def synthetic_projection(rows, phase, calls):
    r = torch.arange(rows, dtype=torch.int32)
    packed = ((r + phase) % 251).byte().view(-1, 1).expand(-1, 2560).contiguous()
    scale = ((r % 13).float() / 16 + 0.125).bfloat16()[:, None].expand(-1, 40).contiguous()
    minimum = (-8 * scale.float()).bfloat16()
    project = Int4Linear(packed, scale, minimum, (rows, 5120), backend="reference")
    # Supply CPU stand-ins for the pre-packed CUDA tensors and their GEMM/GEMV.
    project.backend = "cuda"
    project.gdn_lane_layout = "gdn_lane_pair"

    def forward(x):
        calls.append((rows, x.size(0)))
        return torch.stack([sample_values(project.qweight, project.scale, project.minimum, row)
                            for row in x], dim=0).bfloat16()

    project.forward = forward
    return project


def layer(calls):
    cfg = Qwen35Config(hidden_size=5120, intermediate_size=17408, vocab_size=248320,
                       num_hidden_layers=2, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
                       layer_types=("linear_attention", "full_attention"), linear_num_key_heads=16,
                       linear_num_value_heads=48, linear_key_head_dim=128, linear_value_head_dim=128,
                       linear_conv_kernel_dim=4)
    with torch.device("meta"):
        model = GatedDeltaNet(cfg, 0, "reference")
    model.in_proj_qkv = synthetic_projection(10240, 3, calls)
    model.in_proj_z = synthetic_projection(6144, 11, calls)
    model.in_proj_a = nn.Linear(5120, 48, bias=False, dtype=torch.bfloat16)
    model.in_proj_b = nn.Linear(5120, 48, bias=False, dtype=torch.bfloat16)
    model.conv1d = nn.Conv1d(10240, 10240, 1, groups=10240, bias=False, dtype=torch.bfloat16)
    model.out_proj = nn.Identity()
    model.A_log = nn.Parameter(torch.zeros(48))
    model.dt_bias = nn.Parameter(torch.ones(48))
    model.norm = RMSNorm(128, 1e-6, gated=True)
    return model


def test_merge_preserves_buffer_bytes_and_prefill_views():
    model = layer([])
    old = [(getattr(p, k)) for p in (model.in_proj_qkv, model.in_proj_z) for k in FIELDS]
    with patch("mini_llm.ops.int4_linear.extension", return_value=None) as resolver:
        model.prepare_stacked_qkv_z()
        model.prepare_stacked_qkv_z()
    resolver.assert_called_once_with("gemv_group128_gdn_lane_pair")
    new = [(getattr(p, k)) for p in (model.in_proj_qkv, model.in_proj_z) for k in FIELDS]
    for i, (source, target) in enumerate(zip(old, new, strict=True)):
        joint = model.stacked_qkv_z[i % 3]
        assert torch.equal(source, target)
        assert target.is_contiguous()
        assert target.untyped_storage().data_ptr() == joint.untyped_storage().data_ptr()
        assert target.storage_offset() == (0 if i < 3 else old[i - 3].numel())
    assert sum(p.nbytes for p in old) == sum(p.untyped_storage().nbytes() for p in model.stacked_qkv_z)


def test_single_row_merges_and_multi_row_keeps_two_calls():
    calls = []
    model = layer(calls)

    def fake_gemv(q, scale, minimum, x, group):
        assert group == 128 and x.shape == (5120,)
        calls.append((len(q), 1))
        return sample_values(q, scale, minimum, x)

    def fake_delta(q, k, v, decay, beta, state, backend):
        return v, state.recurrent + 1

    def run(rows, merge):
        model.fuse_qkv_z = merge
        h = torch.arange(rows * 5120, dtype=torch.int32).reshape(rows, 5120).bfloat16()
        state = SimpleNamespace(initialized=False, recurrent=torch.zeros(1))
        calls.clear()
        y = model(h, state)
        assert state.initialized and torch.equal(state.recurrent, torch.ones(1))
        return y, calls.copy()

    with torch.inference_mode(), patch("mini_llm.ops.int4_linear.extension", return_value=fake_gemv), \
            patch("mini_llm.models.qwen3_5.model.conv_forward", side_effect=lambda qkv, *_: qkv), \
            patch("mini_llm.models.qwen3_5.model.delta_forward", side_effect=fake_delta):
        model.prepare_stacked_qkv_z()
        for rows in (1, 2):
            original, before = run(rows, False)
            trial, after = run(rows, True)
            assert torch.isfinite(trial).all() and torch.equal(original.view(torch.int16), trial.view(torch.int16))
            assert before == [(10240, rows), (6144, rows)]
            assert after == ([(16384, 1)] if rows == 1 else before)
