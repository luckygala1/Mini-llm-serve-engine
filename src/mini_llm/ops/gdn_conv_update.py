"""Fused width-four, BF16 causal convolution for initialized GDN state."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(X, STATE, W, Y, C: tl.constexpr, BLOCK: tl.constexpr):
    ch = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ch < C
    base = ch * 4
    a = tl.load(STATE + base + 1, valid, other=0.)
    b = tl.load(STATE + base + 2, valid, other=0.)
    c = tl.load(STATE + base + 3, valid, other=0.)
    x = tl.load(X + ch, valid, other=0.)
    acc = a.to(tl.float32) * tl.load(W + base, valid, other=0.).to(tl.float32)
    acc = tl.fma(b.to(tl.float32), tl.load(W + base + 1, valid, other=0.).to(tl.float32), acc)
    acc = tl.fma(c.to(tl.float32), tl.load(W + base + 2, valid, other=0.).to(tl.float32), acc)
    acc = tl.fma(x.to(tl.float32), tl.load(W + base + 3, valid, other=0.).to(tl.float32), acc)
    z = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + ch, tl.div_rn(z, 1. + tl.exp(-z)), valid)
    tl.store(STATE + base, a, valid)
    tl.store(STATE + base + 1, b, valid)
    tl.store(STATE + base + 2, c, valid)
    tl.store(STATE + base + 3, x, valid)


def fused_conv_update(x, state, w):
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 1 or x.shape[1] == 0:
        raise ValueError("single-token GDN update expects [1,C,1]")
    if state.shape != (1,x.shape[1],4) or w.shape != (x.shape[1],1,4):
        raise ValueError("single-token GDN update requires width-four state and weights")
    if not x.is_cuda or any(v.device != x.device or v.dtype != torch.bfloat16 or not v.is_contiguous()
                            for v in (x,state,w)):
        raise ValueError("GDN update requires contiguous BF16 buffers on one CUDA device")
    channels = x.shape[1]
    y = torch.empty_like(x)
    _update[(triton.cdiv(channels, 256),)](x, state, w, y, channels, 256)
    return y
