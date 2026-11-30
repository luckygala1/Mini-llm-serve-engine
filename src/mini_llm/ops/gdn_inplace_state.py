"""Reuse the reviewed FLA recurrent kernel with one fixed input/output state."""

from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import torch


FLA_VERSION = "0.6.0"
FLA_SOURCE_SHA256 = "13b7c86656ddc0ece1eab56ebd8fd85a6ad7e1e45096fc4e17a6bba7fa688ed1"


@lru_cache(maxsize=1)
def load_inplace_recurrent():
    if version("flash-linear-attention") != FLA_VERSION:
        raise ValueError("In-place GDN state requires the reviewed FLA package")
    module = import_module("fla.ops.gated_delta_rule.fused_recurrent")
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != FLA_SOURCE_SHA256:
        raise ValueError("In-place GDN state requires the reviewed recurrent kernel source")
    kernel = module.fused_recurrent_gated_delta_rule_fwd_kernel

    def decode(q, k, v, decay, beta, state):
        if (not v.is_cuda or any(t.shape != (1, 1, 48, 128) or t.dtype != torch.bfloat16 for t in (q, k, v))
                or decay.shape != (1, 1, 48) or decay.dtype != torch.float32
                or beta.shape != (1, 1, 48) or beta.dtype != torch.bfloat16
                or state.shape != (1, 48, 128, 128) or state.dtype != torch.float32
                or any(t.device != v.device or not t.is_contiguous() for t in (q, k, v, decay, beta, state))):
            raise ValueError("In-place GDN state requires the contiguous single-token Shared-W4 layout")
        output = torch.empty_like(v)
        # Each CTA owns eight V columns of one head. It loads that state tile
        # before doing any stores, and no other CTA uses those addresses.
        kernel[(48 * 16,)](
            q=q, k=k, v=v, g=decay, gk=None, gv=None, beta=beta, A_log=None, dt_bias=None,
            o=output, h0=state, ht=state, cu_seqlens=None, scale=128.0 ** -0.5, T=1, H=48, HV=48,
            K=128, V=128, BK=128, BV=8, IS_BETA_HEADWISE=True, USE_QK_L2NORM_IN_KERNEL=True,
            APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False, STATE_V_FIRST=False,
            num_warps=1, num_stages=3,
        )
        return output

    return decode
