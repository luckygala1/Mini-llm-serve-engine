"""Single-row BF16 RMSNorm for the measured Qwen decoder width."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_rmsnorm(X, W, Y, EPS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < WIDTH, other=0).to(tl.float32)
    w = tl.load(W + i, mask=i < WIDTH, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    tl.store(Y + i, (x * inv) * (1.0 + w), mask=i < WIDTH)


def decode_rmsnorm(x, weight, eps):
    out = torch.empty_like(x)
    _decode_rmsnorm[(1,)](x, weight, out, eps, 5120, 8192, num_warps=8, enable_fp_fusion=False)
    return out
