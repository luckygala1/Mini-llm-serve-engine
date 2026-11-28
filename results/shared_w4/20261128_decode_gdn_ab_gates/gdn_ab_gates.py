"""Compute the two single-token GDN gates after the stacked INT4 GEMV."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gdn_ab_gates(AB, NEG_EXP_A, DT_BIAS, DECAY, BETA):
    h = tl.arange(0, 64)
    active = h < 48
    b = tl.load(AB + h, active, other=0).to(tl.bfloat16).to(tl.float32)
    a = tl.load(AB + 48 + h, active, other=0).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(DT_BIAS + h, active, other=0).to(tl.float32)
    coefficient = tl.load(NEG_EXP_A + h, active, other=0)
    s = a + bias
    # Keep the CUDA ATen opmath and the default softplus threshold.
    soft = tl.where(s > 20.0, s, libdevice.log1p(libdevice.exp(s)))
    beta = tl.div_rn(1.0, 1.0 + libdevice.exp(-b))
    tl.store(DECAY + h, coefficient * soft, active)
    tl.store(BETA + h, beta, active)


def fused_gdn_ab_gates(ab, negative_exp_a, dt_bias):
    decay = torch.empty((1, 1, 48), dtype=torch.float32, device=ab.device)
    beta = torch.empty((1, 1, 48), dtype=torch.bfloat16, device=ab.device)
    _gdn_ab_gates[(1,)](ab, negative_exp_a, dt_bias, decay, beta,
                        num_warps=2, enable_fp_fusion=False)
    return decay, beta
