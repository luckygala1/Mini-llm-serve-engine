"""The shared g128 GDN layout must preserve both ordered GEMM and W4 GEMV."""
import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear


@pytest.mark.skipif(not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Shared GDN lane layout requires SM120")
@pytest.mark.parametrize(
    "n,k,gemm,layout",
    [
        (10240, 5120, "ordered_qkv_tiled", "gdn_lane_pair"),
        (6144, 5120, "ordered_bn32", "gdn_lane_pair"),
        (5120, 6144, "ordered_out_tiled", "gdn_lane"),
    ],
)
def test_gdn_lane_layout_preserves_prefill_and_decode(n, k, gemm, layout):
    rng = torch.Generator(device="cuda").manual_seed(29)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng)
    scale = torch.rand((n, k // 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    minimum = (-8 * scale.float()).bfloat16()
    opts = dict(gemv_backend="decoder_mlp_head_vec4", gemm_backend=gemm)
    original = Int4Linear(q, scale, minimum, (n, k), **opts)
    packed = Int4Linear(q, scale, minimum, (n, k), **opts, gdn_lane_layout=layout)
    assert set(original._buffers) == set(packed._buffers)
    assert packed.qweight.untyped_storage().nbytes() == q.numel()
    assert not torch.equal(q, packed.qweight)
    assert torch.equal(original.dequantize(), packed.dequantize())

    x = torch.randn((129, k), dtype=torch.bfloat16, device="cuda", generator=rng)
    for rows in (2, 16, 48, 49, 64, 65, 80, 81, 96, 97, 128, 129):
        expected = original(x[:rows])
        actual = packed(x[:rows])
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    static_x = x[0].clone()
    for _ in range(2):
        packed(static_x, raw_gemv=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = packed(static_x, raw_gemv=True)
    for source in x[:2]:
        static_x.copy_(source)
        graph.replay()
        expected = original(source, raw_gemv=True)
        assert torch.isfinite(expected).all()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    with pytest.raises(ValueError, match="minimum"):
        Int4Linear(q, scale, torch.zeros_like(minimum), (n, k), **opts, gdn_lane_layout=layout)
