"""Q/K FP32 statistics preserving the measured CUDA mean reduction order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_and_square(x):
    x = x.to(tl.bfloat16).to(tl.float32)
    return x * x


@triton.jit
def _ordered_mean(row, is_query):
    lane = tl.arange(0, 32)
    col = lane * 4
    a0 = _cast_and_square(tl.load(row + col))
    a1 = _cast_and_square(tl.load(row + col + 1))
    a2 = _cast_and_square(tl.load(row + col + 2))
    a3 = _cast_and_square(tl.load(row + col + 3))
    b0 = _cast_and_square(tl.load(row + col + 128))
    b1 = _cast_and_square(tl.load(row + col + 129))
    b2 = _cast_and_square(tl.load(row + col + 130))
    b3 = _cast_and_square(tl.load(row + col + 131))
    if is_query:
        # Q: 32 lanes accumulate two vec4 loads before combining components.
        total = (((a0 + b0) + (a1 + b1)) + (a2 + b2)) + (a3 + b3)
    else:
        # K: 64 lanes combine components before pairing the two warps.
        total = (((a0 + a1) + a2) + a3) + (((b0 + b1) + b2) + b3)
    # The lane-zero dependency tree matches descending shuffle-down offsets.
    for shift in tl.static_range(4, -1, -1):
        total += tl.gather(total, lane ^ (1 << shift), axis=0)
    return tl.sum(tl.gather(total, tl.arange(0, 1), axis=0), 0) * (1.0 / 256.0)


@triton.jit
def _square_qk(Y, Q, K):
    h = tl.program_id(0)
    col = tl.arange(0, 256)
    if h < 24:
        tl.store(Q + h * 256 + col, _cast_and_square(tl.load(Y + h * 512 + col)))
    else:
        offset = (h - 24) * 256 + col
        tl.store(K + offset, _cast_and_square(tl.load(Y + 12288 + offset)))


@triton.jit
def _prepare(Y, WQ, WK, COS, SIN, IQ, IK, Q, K, V, G, STATS, ROTARY: tl.constexpr,
             ORDERED: tl.constexpr, SAVE_STATS: tl.constexpr, EPS: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, 256)
    if h < 28:
        if h < 24:
            offset = h * 512 + j
            w = tl.load(WQ + j).to(tl.float32)
            tl.store(G + h * 256 + j, tl.load(Y + offset + 256).to(tl.bfloat16))
        else:
            offset = 12288 + (h - 24) * 256 + j
            w = tl.load(WK + j).to(tl.float32)
        if ORDERED:
            mean = _ordered_mean(Y + offset, h < 24)
        else:
            mean = tl.load(IQ + h) if h < 24 else tl.load(IK + h - 24)
        scale = tl.rsqrt(mean + EPS)
        if SAVE_STATS:
            tl.store(STATS + h, scale)
        x = tl.load(Y + offset).to(tl.bfloat16).to(tl.float32)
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


def prepare(y, q_weight, k_weight, cos, sin, eps, *, mode, save_stats=False):
    if mode not in ("ordered", "native_mean"):
        raise ValueError(f"Unknown Q/K statistics mode {mode!r}")
    if (not y.is_cuda or y.shape != (14336,) or y.dtype != torch.float32 or not y.is_contiguous()
            or cos.shape != sin.shape or cos.numel() != 64
            or q_weight.shape != (256,) or k_weight.shape != (256,)
            or any(t.device != y.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (q_weight, k_weight, cos, sin))):
        raise ValueError("Expected the contiguous Shared-W4 QKV layout")
    opts = dict(device=y.device, dtype=torch.bfloat16)
    q = torch.empty((1, 24, 256), **opts)
    k = torch.empty((1, 4, 256), **opts)
    v = torch.empty_like(k)
    gate = torch.empty_like(q)
    stats = torch.empty((28,), device=y.device, dtype=torch.float32) if save_stats else y
    iq = ik = y
    if mode == "native_mean":
        qs = torch.empty((24, 256), device=y.device, dtype=torch.float32)
        ks = torch.empty((4, 256), device=y.device, dtype=torch.float32)
        _square_qk[(28,)](y, qs, ks, num_warps=4, enable_fp_fusion=False)
        iq, ik = qs.mean(-1), ks.mean(-1)
    _prepare[(32,)](y, q_weight, k_weight, cos, sin, iq, ik, q, k, v, gate, stats, 64,
                    mode == "ordered", save_stats, eps,
                    num_warps=1 if mode == "ordered" else 4, enable_fp_fusion=False)
    return (q, k, v, gate, stats) if save_stats else (q, k, v, gate)
