"""Single-token INT4 MLP postprocessing with BF16 intermediate rounding."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up_epilogue(G, U, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + offsets, offsets < N, other=0.).to(tl.bfloat16).to(tl.float32)
    u = tl.load(U + offsets, offsets < N, other=0.).to(tl.bfloat16).to(tl.float32)
    activated = tl.div_rn(g, 1. + tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offsets, activated * u, offsets < N)


def fused_gate_up(g, u):
    out = torch.empty_like(g, dtype=torch.bfloat16)
    _gate_up_epilogue[(triton.cdiv(g.numel(), 256),)](g, u, out, g.numel(), 256)
    return out
