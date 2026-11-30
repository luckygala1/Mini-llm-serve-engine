"""Single-token Q/K normalization, partial RoPE, and Q/K/V/gate layout."""

import torch
import triton
import triton.language as tl


# This PyTorch CUDA mean uses two distinct vec4 accumulation trees for Q and K.
ORDERED_STATS_TORCH_SHA = "cf30153c4c131c8164ee7798e5022d810682e2cb"


def reference_stats(y, eps):
    # Preserve the reference reduction and rsqrt when the in-kernel reduction differs.
    q, k, _ = y.to(torch.bfloat16).split((12288, 1024, 1024))
    q = q.view(24, 512)[:, :256].float()
    k = k.view(4, 256).float()
    return torch.rsqrt(q.square().mean(-1) + eps), torch.rsqrt(k.square().mean(-1) + eps)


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
def _prepare(Y, WQ, WK, COS, SIN, IQ, IK, Q, K, V, G, ROTARY: tl.constexpr,
             ORDERED: tl.constexpr, EPS: tl.constexpr, SLOT=None, CACHE_SLOTS: tl.constexpr = 0):
    h = tl.program_id(0)
    j = tl.arange(0, 256)
    valid_slot = tl.full((), True, tl.int1)
    kv_offset = tl.full((), 0, tl.int64)
    if CACHE_SLOTS:
        if h >= 24:
            slot = tl.load(SLOT).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < CACHE_SLOTS)
            tl.device_assert(valid_slot, "Paged KV slot out of range")
            kv_offset = slot * 1024
    if h < 28:
        if h < 24:
            row = h * 512
            w = tl.load(WQ + j).to(tl.float32)
            tl.store(G + h * 256 + j, tl.load(Y + row + j + 256).to(tl.bfloat16))
        else:
            row = 12288 + (h - 24) * 256
            w = tl.load(WK + j).to(tl.float32)
        if ORDERED:
            scale = tl.rsqrt(_ordered_mean(Y + row, h < 24) + EPS)
        else:
            scale = tl.load(IQ + h) if h < 24 else tl.load(IK + h - 24)
        x = tl.load(Y + row + j).to(tl.bfloat16).to(tl.float32)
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
            tl.store(K + kv_offset + (h - 24) * 256 + j, result, valid_slot)
    else:
        tl.store(V + kv_offset + (h - 28) * 256 + j, tl.load(Y + 13312 + (h - 28) * 256 + j), valid_slot)


def prepare(y, q_weight, k_weight, cos, sin, eps, *, ordered_stats=False, paged_kv=None):
    rotary = cos.numel()
    if (not y.is_cuda or y.shape != (14336,) or y.dtype != torch.float32 or not y.is_contiguous()
            or cos.shape != sin.shape or rotary < 2 or rotary > 256 or rotary % 2
            or q_weight.shape != (256,) or k_weight.shape != (256,)
            or any(t.device != y.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (q_weight, k_weight, cos, sin))):
        raise ValueError("QKV prepare requires the contiguous SM120 Shared-W4 layouts")
    if ordered_stats and (rotary != 64 or torch.version.git_version != ORDERED_STATS_TORCH_SHA):
        raise ValueError("Ordered Q/K statistics require partial RoPE width 64 and the validated PyTorch CUDA mean")
    opts = dict(device=y.device, dtype=torch.bfloat16)
    q = torch.empty((1, 24, 256), **opts)
    slot, cache_slots = None, 0
    if paged_kv is None:
        k = torch.empty((1, 4, 256), **opts)
        v = torch.empty_like(k)
    else:
        k, v, slot = paged_kv
        if (not ordered_stats or k.ndim != 4 or k.shape[0] == 0 or k.shape[1:] != (16, 4, 256)
                or v.shape != k.shape or k.data_ptr() == v.data_ptr()
                or any(t.dtype != torch.bfloat16 or t.device != y.device or not t.is_contiguous() for t in (k, v))
                or slot.shape != (1,) or slot.dtype != torch.long or slot.device != y.device):
            raise ValueError("Direct KV write requires separate contiguous BF16 pages and one GPU physical slot")
        cache_slots = k.shape[0] * k.shape[1]
    gate = torch.empty_like(q)
    iq, ik = (y, y) if ordered_stats else reference_stats(y, eps)
    _prepare[(32,)](y, q_weight, k_weight, cos, sin, iq, ik, q, k, v, gate,
                    rotary, ordered_stats, eps, slot, cache_slots,
                    num_warps=1 if ordered_stats else 4, enable_fp_fusion=False, debug=bool(cache_slots))
    return (q, k, v, gate) if paged_kv is None else (q, None, None, gate)
