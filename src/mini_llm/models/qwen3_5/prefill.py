"""Opt-in Tensor Core Prefill policies for the measured Shared-W4 model."""

import torch

from mini_llm.ops.int4_linear import Int4Linear

from .model import GatedDeltaNet, MLP


TENSOR_CORE_PREFILL_POLICIES = ("off", "mlp", "mlp-gdn-upper-half", "mlp-gdn-all")

_MLP = {"gate_proj": (17408, 5120), "up_proj": (17408, 5120), "down_proj": (5120, 17408)}
_GDN = {"in_proj_qkv": (10240, 5120), "in_proj_z": (6144, 5120), "out_proj": (5120, 6144)}


def configure_tensor_core_prefill(model, policy):
    """Set a policy after weights have been loaded and repacked for Decode."""
    if policy not in TENSOR_CORE_PREFILL_POLICIES:
        raise ValueError(f"Unknown Tensor Core Prefill policy {policy!r}")

    selected = set()
    if policy != "off":
        if len(model.layers) != 64:
            raise ValueError("Tensor Core Prefill requires the 64-layer Shared-W4 model")
        if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
            raise ValueError("Tensor Core Prefill requires FP32 BF16 GEMM accumulation")
        for index, layer in enumerate(model.layers):
            if not isinstance(layer.mlp, MLP):
                raise ValueError("Tensor Core Prefill requires Shared-W4 MLPs")
            selected.update(_eligible_projections(layer.mlp, _MLP))
            if isinstance(getattr(layer, "linear_attn", None), GatedDeltaNet) and (
                    policy == "mlp-gdn-all" or (policy == "mlp-gdn-upper-half" and index >= 32)):
                selected.update(_eligible_projections(layer.linear_attn, _GDN))
        expected = {"mlp": 192, "mlp-gdn-upper-half": 264, "mlp-gdn-all": 336}[policy]
        if len(selected) != expected or len({m.qweight.device for m in selected}) != 1:
            raise ValueError("Tensor Core Prefill requires the measured Shared-W4 projection layout on one GPU")
        device = next(iter(selected)).qweight.device
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("Tensor Core Prefill requires a Shared-W4 checkpoint on SM120")

    for m in model.modules():
        if isinstance(m, Int4Linear):
            m.tensor_core_prefill_enabled = m in selected
    return len(selected)


def _eligible_projections(module, shapes):
    for name, shape in shapes.items():
        proj = getattr(module, name)
        if (not isinstance(proj, Int4Linear) or proj.backend != "cuda"
                or (proj.out_features, proj.in_features) != shape
                or proj.group_size != 128 or proj.bias is not None):
            raise ValueError(f"Unexpected Shared-W4 projection for Tensor Core Prefill: {name}")
        yield proj
