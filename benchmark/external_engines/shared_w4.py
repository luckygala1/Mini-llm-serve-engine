"""Load the pinned symmetric, K-packed g128 comparison checkpoint into Mini."""
import sys

import torch
from safetensors import safe_open
from torch import nn

from mini_llm.models.qwen3_5.loader import replace_module
from mini_llm.models.qwen3_5.ops import TextRotary
from mini_llm.ops.int4_linear import Int4Linear, gemm_kind


def load_linears_and_dense(model, filename, device, *, expected_linears, linear_backend, gemm_backend="bn32", symmetric_vec4=False, paired_down=False, paired_gate_up=False, gdn_lane_pack=False, packed_lm_head=False):
    """Populate a meta-model, retaining only the INT4 codes and BF16 group parameters."""
    if gdn_lane_pack and gemm_backend != "ordered_prefill_gdn_ab":
        raise ValueError("GDN lane packing requires ordered_prefill_gdn_ab")
    if sys.byteorder != "little":
        raise ValueError("W4 int32 byte views require a little-endian host")
    used = set()
    count = dense = 0
    with safe_open(str(filename), framework="pt", device="cpu") as tensors:
        keys = set(tensors.keys())
        def read(name):
            if name in used:
                raise ValueError(f"Duplicate tensor consumption: {name}")
            used.add(name)
            return tensors.get_tensor(name)

        for packed_key in sorted(k for k in keys if k.endswith(".weight_packed")):
            stem = packed_key.removesuffix(".weight_packed")
            if not stem.startswith("model."):
                raise ValueError(f"Unexpected packed tensor: {stem}")
            name = stem.removeprefix("model.")
            old = model.get_submodule(name)
            shape = read(stem + ".weight_shape")
            if shape.dtype != torch.int64 or list(shape.shape) != [2]:
                raise ValueError(f"Invalid weight_shape for {name}")
            n, k = shape.tolist()
            if (not isinstance(old, nn.Linear) or old.bias is not None or
                    tuple(old.weight.shape) != (n, k) or k % 128):
                raise ValueError(f"Unsupported g128 matrix: {name}")
            words = read(packed_key)
            scales = read(stem + ".weight_scale").to(device)
            if words.dtype != torch.int32 or tuple(words.shape) != (n, k // 8):
                raise ValueError(f"Invalid packed codes: {name}")
            if scales.dtype != torch.bfloat16 or tuple(scales.shape) != (n, k // 128):
                raise ValueError(f"Invalid BF16 scales: {name}")
            exact_min = -8 * scales.float()
            minimum = exact_min.bfloat16()
            if not torch.isfinite(minimum).all() or not torch.equal(minimum.float(), exact_min):
                raise ValueError(f"Unrepresentable BF16 minimum: {name}")
            qweight = words.contiguous().view(torch.uint8).to(device)
            role = ".".join(name.split(".")[-2:])
            gdn_layout = {
                "linear_attn.in_proj_qkv": "gdn_lane_pair",
                "linear_attn.in_proj_z": "gdn_lane_pair",
                "linear_attn.out_proj": "gdn_lane",
            }.get(role) if gdn_lane_pack else None
            replace_module(model, name, Int4Linear(
                qweight, scales, minimum, (n, k), 128, backend=linear_backend,
                gemm_backend=gemm_kind(gemm_backend, name, (n, k), 128), gemv_backend="decoder_mlp_head_vec4",
                symmetric_vec4=symmetric_vec4 and name.endswith(
                    (".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj")),
                gdn_lane_layout=gdn_layout,
                paired_down=paired_down and name.endswith(".mlp.down_proj"),
                paired_gate_up=paired_gate_up and name.endswith((".mlp.gate_proj", ".mlp.up_proj")),
            ))
            count += 1
        if count != expected_linears:
            raise ValueError(f"Expected {expected_linears} packed Linear modules, got {count}")
        for name, old in list(model.named_parameters()):
            disk_name = name if name == "lm_head.weight" else "model." + name
            value = read(disk_name)
            if value.dtype != torch.bfloat16 or old.shape != value.shape:
                raise ValueError(f"Invalid dense parameter: {name}")
            if packed_lm_head and name == "lm_head.weight":
                from mini_llm.ops.bf16_lm_head import PackedBF16Head

                model.lm_head = PackedBF16Head(value, device)
                dense += 1
                continue
            parent, _, leaf = name.rpartition(".")
            model.get_submodule(parent)._parameters[leaf] = nn.Parameter(value.to(device), requires_grad=False)
            dense += 1
        if used != keys:
            raise ValueError(f"Unconsumed checkpoint tensors: {sorted(keys-used)[:5]}")
    for module in model.modules():
        if isinstance(module, TextRotary):
            module.initialize(device)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("The model still contains unmaterialized tensors")
    model.eval().requires_grad_(False)
    return {"packed_linears": count, "dense_parameters": dense, "consumed_tensor_keys": len(used)}
