"""One gate/up layout for exact Prefill and Decode on the Shared-W4 shape."""
import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear


@pytest.mark.skipif(not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Paired gate/up is verified on SM120")
def test_paired_gate_up_matches_full_k_gemv_and_all_ordered_prefill_tiles():
    n, k = 17408, 5120
    rng = torch.Generator(device="cuda").manual_seed(32)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng)
    s = torch.rand((n, k // 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    m = (-8 * s.float()).bfloat16()
    opts = dict(gemv_backend="decoder_mlp_head_vec4", gemm_backend="ordered_gate_up_tiled",
                symmetric_vec4=True)
    original = Int4Linear(q, s, m, (n, k), **opts)
    other = Int4Linear(q, s, m, (n, k), paired_gate_up=True, **opts)
    assert other.decode_gemv_kind() == "gemv_group128_vec4_paired_gate_up"
    assert set(other._buffers) == set(original._buffers)
    assert other.qweight.untyped_storage().nbytes() == q.numel()
    x = torch.randn((129, k), dtype=torch.bfloat16, device="cuda", generator=rng)
    for rows in (1, 2, 16, 48, 49, 96, 97, 128, 129):
        expected = original(x[:rows], raw_gemv=rows == 1)
        actual = other(x[:rows], raw_gemv=rows == 1)
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
