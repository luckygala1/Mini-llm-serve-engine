"""Single-token Q/K normalization, partial RoPE, and Q/K/V/gate layout."""

import torch
import triton
import triton.language as tl


def reference_stats(y, eps):
    # Preserve the reference reduction and rsqrt when the in-kernel reduction differs.
    q, k, _ = y.to(torch.bfloat16).split((12288, 1024, 1024))
    q = q.view(24, 512)[:, :256].float()
    k = k.view(4, 256).float()
    return torch.rsqrt(q.square().mean(-1) + eps), torch.rsqrt(k.square().mean(-1) + eps)


@triton.jit
def _prepare(Y, WQ, WK, COS, SIN, IQ, IK, Q, K, V, G,
             ROTARY: tl.constexpr, EPS: tl.constexpr, NATIVE_STATS: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, 256)
    if h < 28:
        if h < 24:
            offset = h * 512 + j
            w = tl.load(WQ + j).to(tl.float32)
            if NATIVE_STATS:
                scale = tl.load(IQ + h)
            tl.store(G + h * 256 + j, tl.load(Y + offset + 256).to(tl.bfloat16))
        else:
            offset = 12288 + (h - 24) * 256 + j
            w = tl.load(WK + j).to(tl.float32)
            if NATIVE_STATS:
                scale = tl.load(IK + h - 24)
        x = tl.load(Y + offset).to(tl.bfloat16).to(tl.float32)
        if not NATIVE_STATS:
            scale = tl.rsqrt(tl.sum(x * x, 0) / 256.0 + EPS)
        norm = ((x * scale) * (1.0 + w)).to(tl.bfloat16).to(tl.float32)
        partner = tl.where(j < ROTARY, (j + ROTARY // 2) % ROTARY, j)
        shifted = tl.gather(norm, partner, axis=0)
        shifted = tl.where(j < ROTARY // 2, -shifted, shifted)
        cos = tl.load(COS + j, mask=j < ROTARY, other=1).to(tl.float32)
        sin = tl.load(SIN + j, mask=j < ROTARY, other=0).to(tl.float32)
        left = (norm * cos).to(tl.bfloat16).to(tl.float32)
        right = (shifted * sin).to(tl.bfloat16).to(tl.float32)
        result = tl.where(j < ROTARY, left + right, norm)
        if h < 24:
            tl.store(Q + h * 256 + j, result)
        else:
            tl.store(K + (h - 24) * 256 + j, result)
    else:
        tl.store(V + (h - 28) * 256 + j, tl.load(Y + 13312 + (h - 28) * 256 + j))


def prepare(y, q_weight, k_weight, cos, sin, eps, *, native_stats=False):
    rotary = cos.numel()
    if (not y.is_cuda or y.shape != (14336,) or y.dtype != torch.float32 or not y.is_contiguous()
            or cos.shape != sin.shape or rotary < 2 or rotary > 256 or rotary % 2
            or q_weight.shape != (256,) or k_weight.shape != (256,)
            or any(t.device != y.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (q_weight, k_weight, cos, sin))):
        raise ValueError("QKV prepare requires the contiguous SM120 Shared-W4 layouts")
    opts = dict(device=y.device, dtype=torch.bfloat16)
    q = torch.empty((1, 24, 256), **opts)
    k = torch.empty((1, 4, 256), **opts)
    v = torch.empty_like(k)
    gate = torch.empty_like(q)
    iq, ik = reference_stats(y, eps) if native_stats else (y, y)
    _prepare[(32,)](y, q_weight, k_weight, cos, sin, iq, ik, q, k, v, gate,
                    rotary, eps, native_stats, num_warps=4, enable_fp_fusion=False)
    return q, k, v, gate
