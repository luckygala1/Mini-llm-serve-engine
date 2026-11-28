"""Verify layout sharing and numerically identical merged GDN projections."""
from types import SimpleNamespace

import pytest
import torch

from mini_llm.models.qwen3_5.model import GatedDeltaNet
from mini_llm.ops.int4_linear import Int4Linear, extension


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Stacked GDN needs CUDA GEMV")
def test_stacked_gdn_ab_reuses_weight_storage_and_matches_separate():
    cfg = SimpleNamespace(hidden_size=5120, linear_num_value_heads=48,
                          linear_key_head_dim=128, linear_value_head_dim=128,
                          conv_dim=10240, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
    with torch.device("meta"):
        module = GatedDeltaNet(cfg, 0, "transformers")
    for name in ("in_proj_b", "in_proj_a"):
        q = torch.randint(256, (48, 2560), device="cuda", dtype=torch.uint8)
        s = torch.rand((48,40), device="cuda", dtype=torch.bfloat16)
        m = torch.randn_like(s)
        setattr(module, name, Int4Linear(q, s, m, (48,5120), gemv_backend="decoder_mlp_head_vec4"))
    x = torch.randn(1,5120, device="cuda", dtype=torch.bfloat16)
    expected = module.in_proj_b(x), module.in_proj_a(x)
    module.prepare_stacked_ab()
    packed = module.stacked_ab
    module.prepare_stacked_ab()
    assert module.stacked_ab is packed
    for field, weights in zip(("qweight", "scale", "minimum"), packed, strict=True):
        for projection in (module.in_proj_b, module.in_proj_a):
            assert getattr(projection, field).untyped_storage().data_ptr() == weights.untyped_storage().data_ptr()
    actual = extension("gemv_warp_reduce")(*packed, x[0], 128).bfloat16().reshape(1,96).chunk(2, dim=-1)
    for left, right in zip(expected,actual,strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
