"""Process-local symmetric W4 Marlin padding for the checkpoint's N=96 GDN a/b."""
from dataclasses import replace

import torch
from torch.nn import functional as F


def install():
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (
        CompressedTensorsWNA16,
    )
    cls = CompressedTensorsWNA16
    if getattr(cls, "_mini_w4_padding", False):
        return
    process, apply = cls.process_weights_after_loading, cls.apply_weights

    def padded_process(self, layer):
        cfg = self.kernel_config
        k, n = cfg.partition_weight_shape
        if n != 96:
            return process(self, layer)
        if not (cfg.full_weight_shape == (k, n) and k == 5120 and self.symmetric
                and not cfg.has_g_idx and not cfg.zero_points and cfg.weight_type.size_bits == 4
                and cfg.group_size == 128 and self.pack_factor == 8):
            raise ValueError(f"Unexpected layer for W4 GDN padding: {cfg}")
        original_q, original_s = layer.weight_packed.data, layer.weight_scale.data
        assert original_q.shape == (96, 640) and original_s.shape == (96, 40)
        # Marlin's uint4b8 uses nibble 8 for a zero-valued symmetric weight.
        layer.weight_packed.data = F.pad(original_q, (0, 0, 0, 32), value=-2004318072)
        layer.weight_scale.data = F.pad(original_s, (0, 0, 0, 32), value=1)
        assert torch.equal(layer.weight_packed.data[:96], original_q)
        assert torch.equal(layer.weight_scale.data[:96], original_s)
        self.kernel_config = replace(cfg, partition_weight_shape=(k,128), full_weight_shape=(k,128))
        self._mini_original_n = n
        process(self, layer)
        print("SHARED_W4_PAD_N96 K=5120 N=128 original packed values and scales verified", flush=True)

    def padded_apply(self, layer, x, bias):
        n = getattr(self, "_mini_original_n", None)
        if n is None:
            return apply(self, layer, x, bias)
        if bias is not None:
            raise ValueError("Shared-W4 GDN a/b projection must be bias-free")
        return apply(self, layer, x, None)[..., :n].contiguous()

    cls.process_weights_after_loading = padded_process
    cls.apply_weights = padded_apply
    cls._mini_w4_padding = True
