"""One down layout for exact Prefill and Decode on the Shared-W4 shape."""
import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear, extension


@pytest.mark.skipif(not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Paired down is verified on SM120")
def test_paired_down_matches_full_k_gemv_and_all_ordered_prefill_tiles():
    n, k = 5120, 17408
    rng = torch.Generator(device="cuda").manual_seed(32)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng)
    s = torch.rand((n, k // 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    m = (-8 * s.float()).bfloat16()
    opts = dict(gemv_backend="decoder_mlp_head_vec4", gemm_backend="ordered_down_tiled",
                symmetric_vec4=True)
    original = Int4Linear(q, s, m, (n, k), **opts)
    other = Int4Linear(q, s, m, (n, k), paired_down=True, **opts)
    assert other.decode_gemv_kind() == "gemv_group128_vec4_paired_down"
    assert set(other._buffers) == set(original._buffers)
    assert other.qweight.untyped_storage().nbytes() == q.numel()
    x = torch.randn((129, k), dtype=torch.bfloat16, device="cuda", generator=rng)
    for rows in (1, 2, 16, 48, 49, 96, 97, 128, 129):
        expected = original(x[:rows], raw_gemv=rows == 1)
        actual = other(x[:rows], raw_gemv=rows == 1)
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Paired loads require CUDA")
def test_paired_loads_keep_generic_schedule_for_other_shapes():
    n, k = 7, 3072
    rng = torch.Generator(device="cuda").manual_seed(21)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng)
    s = torch.rand((n, k // 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    m = (-8 * s.float()).bfloat16()
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda", generator=rng)
    paired = q.reshape(n, k // 1024, 2, 4, 32, 2).permute(0, 1, 3, 4, 2, 5).contiguous()
    expected = extension("gemv_group128_vec4_symmetric")(q, s, m, x, 128)
    actual = extension("gemv_group128_vec4_paired_down")(paired.view_as(q), s, m, x, 128)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
