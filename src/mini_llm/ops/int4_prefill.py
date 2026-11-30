"""Materialize an existing g128 weight layout for one BF16 Tensor Core GEMM.

The UINT4 arithmetic comes from the archived Shared-W4 single-launch unpack
probe. Addressing the packed layouts directly avoids a second packed buffer.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _packed_offset(row, byte, k: tl.constexpr, layout: tl.constexpr):
    if layout == "paired_gate_up":
        return (row // 2) * k + (byte // 2) * 4 + (row % 2) * 2 + byte % 2
    elif layout == "paired_down":
        return (row * (k // 2) + (byte // 512) * 512 + ((byte % 256) // 2) * 4
                + ((byte % 512) // 256) * 2 + byte % 2)
    elif layout == "gdn_lane_pair":
        return (row // 2) * k + (byte // 64) * 128 + (byte % 32) * 4 + (row % 2) * 2 + (byte // 32) % 2
    elif layout == "gdn_lane":
        return row * (k // 2) + (byte // 64) * 64 + (byte % 32) * 2 + (byte // 32) % 2
    else:
        tl.static_assert(layout == "row_major")
        return row * (k // 2) + byte


@triton.jit
def _unpack(q, scale, minimum, output, n: tl.constexpr, k: tl.constexpr,
            layout: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < n * k
    row, col = i // k, i % k
    offset = _packed_offset(row, col // 2, k, layout)
    packed = tl.load(q + offset, valid, other=0).to(tl.uint32)
    value = ((packed >> ((col % 2) * 4)) & 15).to(tl.float32)
    s = tl.load(scale + i // 128, valid, other=0).to(tl.float32)
    m = tl.load(minimum + i // 128, valid, other=0).to(tl.float32)
    tl.store(output + i, tl.fma(value, s, m).to(tl.bfloat16), valid)


def unpack_bf16(q, scale, minimum, layout):
    n, k = q.shape[0], 2 * q.shape[1]
    if (not q.is_cuda or q.dtype != torch.uint8 or not n or not k or k % 128
            or any(g.shape != (n, k // 128) or g.dtype != torch.bfloat16 or g.device != q.device
                   for g in (scale, minimum))
            or not all(t.is_contiguous() for t in (q, scale, minimum))):
        raise ValueError("Tensor Core Prefill expects contiguous CUDA UINT4 g128 with BF16 group parameters")
    if (layout not in {"row_major", "paired_gate_up", "paired_down", "gdn_lane_pair", "gdn_lane"}
            or (layout in {"paired_gate_up", "gdn_lane_pair"} and n % 2)
            or (layout == "paired_down" and k % 1024)):
        raise ValueError("Invalid Tensor Core Prefill packed layout")
    weight = torch.empty((n, k), dtype=torch.bfloat16, device=q.device)
    block = 512
    _unpack[(triton.cdiv(n * k, block),)](q, scale, minimum, weight, n, k, layout, block)
    return weight


def linear(x, q, scale, minimum, layout):
    return F.linear(x, unpack_bf16(q, scale, minimum, layout))
