"""Executed on the rented GPU after building; CPU skips are not GPU passes."""
import torch
import pytest
from mini_llm.ops.int4_linear import Int4Linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_migrated_cuda_and_reference_on_exact_power_two_inputs(rows):
    n, k, group = 7, 128, 128
    codes = (torch.arange(n * k).view(n, k) % 16).to(torch.uint8)
    q = codes[:, 0::2] | (codes[:, 1::2] << 4)
    s = torch.full((n, 1), 0.03125, dtype=torch.bfloat16)
    m = torch.full_like(s, -0.125)
    x = ((torch.arange(rows * k).reshape(rows, k) % 8).float() / 8).bfloat16()
    ref = Int4Linear(q, s, m, (n, k), group, backend="reference")(x)
    op = Int4Linear(q.cuda(), s.cuda(), m.cuda(), (n, k), group)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    x_gpu = x.cuda()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = op(x_gpu)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    assert op.gemv_calls == (rows == 1)
    assert op.gemm_calls == (rows != 1)
    assert op.reference_calls == 0
