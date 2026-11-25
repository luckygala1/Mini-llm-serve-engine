"""Qwen math contracts; adapted from Transformers v5.22.2 (Apache-2.0).

See THIRD_PARTY_NOTICES.integration.md. Reference recurrence is for CPU tests.
The runtime route reuses the installed HF/FLA primitives, not HF model.forward.
"""
from __future__ import annotations
from functools import lru_cache
import importlib
import importlib.metadata

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, *, gated: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width) if gated else torch.zeros(width))
        self.eps, self.gated = eps, gated
        self.fuse_decode_norm = False
        self.fuse_gdn_norm = False

    def forward(self, x, gate=None):
        if (self.fuse_decode_norm and not self.gated and x.is_cuda and x.dtype == torch.bfloat16
                and x.shape[-1] == 5120 and x.numel() == 5120 and x.is_contiguous()
                and self.weight.shape == (5120,) and self.weight.is_contiguous()
                and self.weight.device == x.device and not torch.is_grad_enabled()):
            from mini_llm.ops.decode_rmsnorm import decode_rmsnorm
            return decode_rmsnorm(x, self.weight, self.eps)
        if (self.fuse_gdn_norm and self.gated and gate is not None and x.is_cuda
                and x.shape == gate.shape == (48, 128) and self.weight.shape == (128,)
                and x.dtype == gate.dtype == self.weight.dtype == torch.bfloat16
                and x.device == gate.device == self.weight.device and not torch.is_grad_enabled()
                and x.is_contiguous() and gate.is_contiguous() and self.weight.is_contiguous()):
            from mini_llm.ops.decode_rmsnorm import gated_decode_norm
            return gated_decode_norm(x, gate, self.weight, self.eps)
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        if not self.gated:
            return (z * (1 + self.weight.float())).to(x.dtype)
        if gate is None:
            raise ValueError("Gated norm needs a gate tensor")
        # Match HF's BF16 multiply before the FP32 SiLU gate.
        z = self.weight * z.to(x.dtype)
        return (z * F.silu(gate.float())).to(x.dtype)


class TextRotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim, self.base = config.rotary_dim, config.rope_theta
        self.register_buffer("inv_freq", self._frequencies(None), persistent=False)

    def _frequencies(self, device):
        return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32,
                                                 device=device) / self.dim))

    def initialize(self, device):
        # Rebuild this nonpersistent buffer after meta-device weight construction.
        self.inv_freq = self._frequencies(device)

    def forward(self, positions, dtype):
        # Pure text: the three mRoPE axes have the same position, so recomposition
        # reduces exactly to concatenating the ordinary half-dimension frequencies.
        phase = positions.float().unsqueeze(-1) * self.inv_freq.float()
        return torch.cat((phase.cos(), phase.cos()), -1).to(dtype), \
            torch.cat((phase.sin(), phase.sin()), -1).to(dtype)


def apply_rotary(x, cos, sin):
    d = cos.shape[-1]
    head, tail = x[..., :d], x[..., d:]
    half = d // 2
    rotated = torch.cat((-head[..., half:], head[..., :half]), dim=-1)
    return torch.cat((head * cos.unsqueeze(1) + rotated * sin.unsqueeze(1), tail), dim=-1)


def reference_delta(q, k, v, g, beta, initial_state):
    """Sequential FP32 Gated Delta rule; test/reference path, not optimized."""
    dtype = q.dtype
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q / q.shape[-1] ** 0.5
    state = initial_state.float()
    outputs = []
    for t in range(q.shape[1]):
        qt, kt, vt = q[:, t], k[:, t], v[:, t]
        state = state * g[:, t].exp()[..., None, None]
        prediction = (state * kt.unsqueeze(-1)).sum(-2)
        delta = (vt - prediction) * beta[:, t].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * qt.unsqueeze(-1)).sum(-2))
    return torch.stack(outputs, dim=1).to(dtype), state


@lru_cache(maxsize=1)
def hf_gdn_ops():
    version = importlib.metadata.version("transformers")
    if version != "5.22.2":
        raise RuntimeError(f"Reviewed GDN primitive API requires transformers==5.22.2; found {version}")
    module = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    return module


def conv_forward(qkv, state, weight, backend):
    """qkv is [1, channels, T]; state.conv is [1, channels, kernel_size]."""
    n = qkv.shape[-1]
    if backend == "transformers":
        ops = hf_gdn_ops()
        if state.initialized and n == 1:
            return ops.causal_conv1d_update(qkv, state.conv, weight.squeeze(1), None, "silu")
        history = torch.cat((state.conv, qkv), -1) if state.initialized else qkv
        size = state.conv.shape[-1]
        saved = history[..., -size:]
        if saved.shape[-1] < size:
            saved = F.pad(saved, (size - saved.shape[-1], 0))
        state.conv.copy_(saved)
        return ops.causal_conv1d_fn(history, weight.squeeze(1), None, activation="silu")[..., -n:]
    if backend != "reference":
        raise ValueError(f"Unsupported GDN backend: {backend}")
    history = torch.cat((state.conv, qkv), -1) if state.initialized else qkv
    size = state.conv.shape[-1]
    saved = history[..., -size:]
    if saved.shape[-1] < size:
        saved = F.pad(saved, (size - saved.shape[-1], 0))
    state.conv.copy_(saved)
    out = F.conv1d(history, weight, padding=size - 1, groups=qkv.shape[1])
    return F.silu(out[..., :history.shape[-1]][..., -n:])


def delta_forward(q, k, v, g, beta, state, backend):
    if backend == "reference":
        return reference_delta(q, k, v, g, beta, state.recurrent)
    ops = hf_gdn_ops()
    fn = (ops.torch_recurrent_gated_delta_rule if state.initialized and q.shape[1] == 1
          else ops.torch_chunk_gated_delta_rule)
    return fn(q, k, v, g=g, beta=beta,
              initial_state=state.recurrent if state.initialized else None,
              output_final_state=True, use_qk_l2norm_in_kernel=True)
