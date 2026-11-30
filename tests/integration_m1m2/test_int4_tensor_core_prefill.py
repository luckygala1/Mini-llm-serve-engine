"""Numerical checks for every existing Shared-W4 physical layout."""

import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear, TENSOR_CORE_PREFILL_ROWS


def pack(q, layout):
    n, b = q.shape
    k = 2 * b
    if layout == "paired_gate_up":
        return q.reshape(n // 2, 2, k // 4, 2).permute(0, 2, 1, 3).contiguous().view_as(q)
    if layout == "paired_down":
        return q.reshape(n, k // 1024, 2, 4, 32, 2).permute(0, 1, 3, 4, 2, 5).contiguous().view_as(q)
    if layout == "gdn_lane_pair":
        return q.reshape(n // 2, 2, k // 128, 2, 32).permute(0, 2, 4, 1, 3).contiguous().view_as(q)
    if layout == "gdn_lane":
        return q.reshape(n, k // 128, 2, 32).transpose(2, 3).contiguous().view_as(q)
    return q


def fixture(device):
    n, k = 6, 2048
    rng = torch.Generator(device=device).manual_seed(411)
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=rng)
    groups = torch.arange(n*k//128, dtype=torch.float32, device=device).view(n, k//128)
    scales = ((groups % 7 + 1) * 0.125).to(torch.bfloat16)
    minimum = (-(groups % 11 + 1) * 0.25).to(torch.bfloat16)
    codes = torch.stack((q & 15, q >> 4), -1).reshape(n, -1, 128).float()
    expected = (codes * scales.float().unsqueeze(-1) + minimum.float().unsqueeze(-1)).flatten(1).bfloat16()
    return q, scales, minimum, expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ("row_major", "paired_gate_up", "paired_down", "gdn_lane_pair", "gdn_lane"))
def test_unpack_preserves_weight_bytes_and_group_parameters(layout):
    from mini_llm.ops.int4_prefill import linear, unpack_bf16

    q, scales, minimum, expected = fixture("cuda")
    packed = pack(q, layout)
    assert torch.equal(unpack_bf16(packed, scales, minimum, layout), expected)
    x = torch.randn((49, expected.shape[-1]), dtype=torch.bfloat16, device="cuda")
    assert torch.equal(linear(x, packed, scales, minimum, layout), torch.nn.functional.linear(x, expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_route_preserves_decode_and_ineligible_prefill(monkeypatch):
    from mini_llm.ops import int4_linear
    from mini_llm.ops.int4_prefill import linear

    q, scale, minimum, expected = fixture("cuda")
    routes = []

    def extension(kind):
        routes.append(kind)
        def forward(qweight, scales, minimum, x, groups):
            assert qweight.data_ptr() == q.data_ptr() and groups == 128
            return torch.nn.functional.linear(x, expected).float() if x.ndim == 1 else torch.nn.functional.linear(x, expected)
        return forward

    monkeypatch.setattr(int4_linear, "extension", extension)
    m = Int4Linear(q, scale, minimum, tuple(expected.shape))
    m.tensor_core_prefill_enabled = True
    first, last = TENSOR_CORE_PREFILL_ROWS
    for rows in (1, first - 1, first, last, last + 1):
        x = torch.randn(rows, expected.shape[-1], dtype=torch.bfloat16, device="cuda")
        assert torch.equal(m(x), linear(x, q, scale, minimum, "row_major"))
    assert routes == ["gemv", "bn32", "bn32"]
    assert (m.gemv_calls, m.gemm_calls, m.tensor_core_prefill_calls, m.reference_calls) == (1, 4, 2, 0)
