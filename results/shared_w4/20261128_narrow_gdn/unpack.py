"""Experimental single-launch INT4 to BF16 materialization for the Prefill probe."""
import torch
import triton
import triton.language as tl


@triton.jit
def unpack_kernel(q, scale, minimum, output, size: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < size
    packed = tl.load(q + i // 2, valid, other=0).to(tl.uint32)
    value = ((packed >> ((i % 2) * 4)) & 15).to(tl.float32)
    s = tl.load(scale + i // 128, valid, other=0).to(tl.float32)
    m = tl.load(minimum + i // 128, valid, other=0).to(tl.float32)
    tl.store(output + i, tl.fma(value, s, m).to(tl.bfloat16), valid)


def unpack(q, scale, minimum):
    n, k = q.shape[0], q.shape[1] * 2
    assert k % 128 == 0 and q.is_contiguous() and scale.is_contiguous() and minimum.is_contiguous()
    w = torch.empty((n, k), dtype=torch.bfloat16, device=q.device)
    unpack_kernel[(triton.cdiv(n*k, 512),)](q, scale, minimum, w, n*k, 512)
    return w
