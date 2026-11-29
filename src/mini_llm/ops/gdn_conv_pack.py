"""Fold BF16 conversion, width-four Conv state update, and q/k head expansion."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv_pack(X, STATE, W, QKV, Z, BLOCK: tl.constexpr):
    tile = tl.program_id(0) * BLOCK
    channel = tile + tl.arange(0, BLOCK)
    x = tl.load(X + channel).to(tl.bfloat16)
    if tile < 10240:
        state = STATE + channel * 4
        w = W + channel * 4
        a = tl.load(state + 1)
        b = tl.load(state + 2)
        c = tl.load(state + 3)
        acc = a.to(tl.float32) * tl.load(w).to(tl.float32)
        acc = tl.fma(b.to(tl.float32), tl.load(w + 1).to(tl.float32), acc)
        acc = tl.fma(c.to(tl.float32), tl.load(w + 2).to(tl.float32), acc)
        acc = tl.fma(x.to(tl.float32), tl.load(w + 3).to(tl.float32), acc)
        rounded = acc.to(tl.bfloat16).to(tl.float32)
        activated = tl.div_rn(rounded, 1. + tl.exp(-rounded))
        if tile < 4096:
            # Q and K each contain 16 heads, each shared by three value heads.
            offset = (channel // 128) * 384 + channel % 128
            tl.store(QKV + offset, activated)
            tl.store(QKV + offset + 128, activated)
            tl.store(QKV + offset + 256, activated)
        else:
            tl.store(QKV + channel + 8192, activated)
        tl.store(state, a)
        tl.store(state + 1, b)
        tl.store(state + 2, c)
        tl.store(state + 3, x)
    else:
        tl.store(Z + channel - 10240, x)


def conv_pack(projection, state, weight):
    expected = ((projection, (16384,), torch.float32), (state, (1, 10240, 4), torch.bfloat16),
                (weight, (10240, 1, 4), torch.bfloat16))
    if not projection.is_cuda or any(t.shape != shape or t.dtype != dtype or not t.is_contiguous()
                                     or t.device != projection.device for t, shape, dtype in expected):
        raise ValueError("GDN Conv pack requires contiguous Shared-W4 projection, state and weights")
    qkv = torch.empty((3, 1, 1, 48, 128), device=projection.device, dtype=torch.bfloat16)
    z = torch.empty((48, 128), device=projection.device, dtype=torch.bfloat16)
    _conv_pack[(64,)](projection, state, weight, qkv, z, 256, num_warps=4)
    q, k, v = qkv.unbind(0)
    return q, k, v, z
