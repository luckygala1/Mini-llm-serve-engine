import pytest
import torch
from mini_llm.ops.int4_linear import Int4Linear


def layer(n=7, k=16, g=4, backend="reference", bias=True):
    codes = (torch.arange(n * k).reshape(n, k) % 16).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scale = torch.full((n, k // g), 0.03125, dtype=torch.bfloat16)
    minimum = torch.full_like(scale, -0.125)
    b = torch.arange(n, dtype=torch.bfloat16) / 16 if bias else None
    return Int4Linear(packed, scale, minimum, (n, k), g, b, backend=backend), codes


@pytest.mark.parametrize("shape", [(16,), (1, 16), (2, 3, 16)])
def test_shape_and_unpack(shape):
    op, codes = layer()
    x = torch.arange(torch.tensor(shape).prod()).reshape(shape).bfloat16() / 32
    y = op(x)
    w = codes.float() * 0.03125 - 0.125
    ref = x.float() @ w.T
    if x.numel() > 16:
        ref = ref.bfloat16()
        ref = ref + op.bias
    else:
        ref = ref + op.bias.float()
    torch.testing.assert_close(y, ref.bfloat16(), rtol=0, atol=0)
    assert op.reference_calls == 1
    assert op.gemv_calls == op.gemm_calls == 0


def test_noncontiguous():
    op, _ = layer()
    x = torch.randn(16, 5).bfloat16().T
    assert not x.is_contiguous()
    torch.testing.assert_close(op(x), op(x.contiguous()), rtol=0, atol=0)


def test_cuda_backend_never_silently_falls_back():
    op, _ = layer(backend="cuda")
    with pytest.raises(ValueError, match="requires CUDA"):
        op(torch.ones(16, dtype=torch.bfloat16))
    assert op.reference_calls == 0


@pytest.mark.parametrize("bad_input", [torch.ones(16), torch.ones(15).bfloat16(), torch.empty(0, 16).bfloat16()])
def test_invalid_inputs(bad_input):
    op, _ = layer()
    with pytest.raises(ValueError):
        op(bad_input)


def test_invalid_group_parameters():
    op, _ = layer()
    with pytest.raises(ValueError, match="BF16"):
        Int4Linear(op.qweight, op.scale.float(), op.minimum, (7, 16), 4)


def test_unknown_gemv_backend_is_rejected():
    op, _ = layer()
    with pytest.raises(ValueError, match="GEMV backend"):
        Int4Linear(op.qweight, op.scale, op.minimum, (7, 16), 4,
                   backend="reference", gemv_backend="warp_reduc")


def test_gemv_and_gemm_rounding_contract_differs():
    op, _ = layer(n=1, bias=False)
    op.scale.fill_(0.0037)
    op.minimum.fill_(-0.0031)
    x = torch.randn(16).bfloat16()
    w = op.dequantize()
    a = op(x)
    b = op(x.repeat(2, 1))
    torch.testing.assert_close(a, (w @ x.float()).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(b, (x.repeat(2, 1).float() @ w.bfloat16().float().T).bfloat16(), rtol=0, atol=0)
