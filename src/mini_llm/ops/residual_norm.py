"""Single-row W4 projection epilogue with the current BF16 rounding contract."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_norm(X, P, W, R, Y, EPS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < WIDTH, other=0).to(tl.float32)
    p = tl.load(P + i, mask=i < WIDTH, other=0).to(tl.bfloat16).to(tl.float32)
    r = (x + p).to(tl.bfloat16)
    tl.store(R + i, r, mask=i < WIDTH)
    z = r.to(tl.float32)
    w = tl.load(W + i, mask=i < WIDTH, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, axis=0) / WIDTH + EPS)
    tl.store(Y + i, (z * inv) * (1.0 + w), mask=i < WIDTH)


def residual_norm(x, projection, weight, eps):
    if (not x.is_cuda or x.shape != (1, 5120) or projection.shape != x.shape
            or weight.shape != (5120,) or x.dtype != weight.dtype or x.dtype != torch.bfloat16
            or projection.dtype != torch.float32
            or any(t.device != x.device or not t.is_contiguous() for t in (x, projection, weight))):
        raise ValueError("Residual norm expects the single-row Shared-W4 Decode layout")
    residual, normalized = torch.empty_like(x), torch.empty_like(x)
    _residual_norm[(1,)](x, projection, weight, residual, normalized, eps, 5120, 8192,
                         num_warps=8, enable_fp_fusion=False)
    return residual, normalized
