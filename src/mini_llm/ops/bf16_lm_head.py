"""Opt-in lossless BF16 storage for the Shared-W4 single-token LM Head."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _extension():
    try:
        from mini_llm.ops import _bf16_lm_head_packed
    except ImportError as exc:
        raise RuntimeError(
            "Build the packed LM Head with python setup_int4.py --lmhead-only build_ext --inplace"
        ) from exc
    return _bf16_lm_head_packed


def _pack(weight, device):
    import numpy as np

    n, k = weight.shape
    words = weight.view(torch.int16).numpy().view(np.uint16)
    low = torch.empty((n, k), dtype=torch.uint8, device=device)
    codes = torch.empty((n, k // 4), dtype=torch.int16, device=device)
    groups = torch.empty((n, k // 128), dtype=torch.int32, device=device)
    escapes = []
    count = 0
    for start in range(0, n, 256):
        source = words[start:start + 256]
        exponents = ((source >> 7) & 255).astype(np.uint8)
        rare = (exponents < 109) | (exponents > 123)
        keep = rare.reshape(-1, 128).any(axis=1)
        tail = exponents.reshape(-1, 128)[keep]
        offsets = np.full(keep.shape, -1, dtype=np.int32)
        offsets[keep] = np.arange(count, count + len(tail), dtype=np.int32)
        count += len(tail)
        if tail.size:
            escapes.append(tail)
        index = np.where(rare, 15, exponents - 109).astype(np.uint16)
        index = index[:, 0::4] | (index[:, 1::4] << 4) | (index[:, 2::4] << 8) | (index[:, 3::4] << 12)
        sign_mantissa = ((source & 127) | ((source >> 8) & 128)).astype(np.uint8)
        end = start + len(source)
        low[start:end].copy_(torch.from_numpy(sign_mantissa))
        codes[start:end].copy_(torch.from_numpy(index.view(np.int16)))
        groups[start:end].copy_(torch.from_numpy(offsets.reshape(-1, k // 128)))
    extra = torch.from_numpy(np.concatenate(escapes)) if escapes else torch.empty(0, dtype=torch.uint8)
    return low, codes, groups, extra.to(device)


class PackedBF16Head(nn.Module):
    """Keep one encoded allocation set and restore dense BF16 only for eager calls."""

    def __init__(self, weight: torch.Tensor, device):
        super().__init__()
        if (weight.device.type != "cpu" or weight.dtype != torch.bfloat16
                or weight.ndim != 2 or not weight.is_contiguous()):
            raise ValueError("Packed LM Head requires a contiguous CPU BF16 weight")
        self.out_features, self.in_features = weight.shape
        device = torch.device(device)
        if (device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0)
                or self.in_features != 5120 or not 0 < self.out_features <= 248320
                or self.out_features % 4):
            raise ValueError("Packed LM Head requires SM120 and the validated 5120-wide geometry")
        _extension()
        names = ("sign_mantissa", "exponent_codes", "escape_groups", "escape_exponents")
        for name, tensor in zip(names, _pack(weight.detach(), device), strict=True):
            self.register_buffer(name, tensor)

    def _packed(self):
        return self.sign_mantissa, self.exponent_codes, self.escape_groups, self.escape_exponents

    def unpack(self):
        return _extension().unpack(self.out_features, *self._packed())

    def forward(self, x):
        return F.linear(x, self.unpack())

    def forward_decode(self, x):
        if x.shape != (1, self.in_features):
            raise ValueError("Packed LM Head Decode requires one activation row")
        # Contiguous views can have an unaligned storage offset.
        if not x.is_contiguous() or x.storage_offset() % 4:
            x = x.clone(memory_format=torch.contiguous_format)
        return _extension().gemv(x, self.out_features, *self._packed())
