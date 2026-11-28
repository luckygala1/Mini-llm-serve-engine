"""Run actual Attention plumbing with deterministic CPU projection stand-ins."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from mini_llm.models.qwen3_5.model import PagedAttention
from mini_llm.ops.int4_linear import Int4Linear

WIDTHS = (12288, 1024, 1024)
FIELDS = ("qweight", "scale", "minimum")


def project(q, scale, minimum, x):
    return q[:, 0].float() * scale[:, 0].float() + minimum[:, 0].float() + x[0].float()


def layer(calls):
    class Backend:
        def forward(self, q, k, v, *_):
            calls.append(("attention", q.clone(), k.clone(), v.clone()))
            return q + k.repeat_interleave(6, dim=1) + v.repeat_interleave(6, dim=1)

    cfg = SimpleNamespace(hidden_size=5120, head_dim=256, num_attention_heads=24,
                          num_key_value_heads=4, attention_bias=False, rms_norm_eps=1e-6)
    with torch.device("meta"):
        attn = PagedAttention(cfg, Backend(), 0)
    attn.q_norm = nn.Identity()
    attn.k_norm = nn.Identity()
    attn.o_proj = nn.Identity()
    for i, (name, width) in enumerate(zip(("q_proj", "k_proj", "v_proj"), WIDTHS, strict=True)):
        r = torch.arange(width, dtype=torch.int32)
        q = ((r + i) % 63).byte()[:, None].expand(-1, 2560).contiguous()
        scale = ((r % 13).float() / 32 + 0.125).bfloat16()[:, None].expand(-1, 40).contiguous()
        minimum = (-8 * scale.float()).bfloat16()
        linear = Int4Linear(q, scale, minimum, (width, 5120), backend="cuda",
                            gemv_backend="decoder_mlp_head_vec4")

        def forward(x, projection=linear):
            calls.append((projection.out_features, x.size(0)))
            return torch.stack([project(projection.qweight, projection.scale, projection.minimum, row)
                                for row in x]).bfloat16()

        linear.forward = forward
        setattr(attn, name, linear)
    return attn


def test_stacked_attention_storage_offsets():
    attn = layer([])
    projections = (attn.q_proj, attn.k_proj, attn.v_proj)
    before = [[getattr(p, f) for f in FIELDS] for p in projections]
    with patch("mini_llm.ops.int4_linear.extension", return_value=None) as resolver:
        attn.prepare_stacked_qkv()
        attn.prepare_stacked_qkv()
    resolver.assert_called_once_with("gemv_group128_w4")
    for i, p in enumerate(projections):
        for field, old, joint in zip(FIELDS, before[i], attn.stacked_qkv, strict=True):
            view = getattr(p, field)
            assert torch.equal(old, view) and view.is_contiguous()
            assert view.untyped_storage().data_ptr() == joint.untyped_storage().data_ptr()
            assert view.storage_offset() == sum(row.out_features for row in projections[:i]) * view.size(1)


def test_decode_stacks_prefill_preserves_split_and_query_gate():
    calls = []
    attn = layer(calls)

    def cuda_double(q, s, m, x, group):
        assert group == 128 and x.shape == (5120,)
        calls.append((len(q), 1))
        return project(q, s, m, x)

    def run(rows, stacked):
        attn.fuse_qkv = stacked
        calls.clear()
        x = torch.arange(rows * 5120).reshape(rows, 5120).bfloat16()
        out = attn(x, None, None, None, None)
        return out, calls[:-1], calls[-1][1:]

    with torch.inference_mode(), patch("mini_llm.ops.int4_linear.extension", return_value=cuda_double), \
            patch("mini_llm.models.qwen3_5.model.apply_rotary", side_effect=lambda x,*_: x):
        attn.prepare_stacked_qkv()
        for rows in (1, 2):
            original, separate, before = run(rows, False)
            merged, after, observed = run(rows, True)
            assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                       for a,b in zip(before, observed, strict=True))
            assert torch.isfinite(merged).all() and torch.equal(original.view(torch.int16), merged.view(torch.int16))
            assert after == ([(14336, 1)] if rows==1 else separate)
