"""Tensor-by-tensor loading: never materialize a full 27B BF16 model first."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from mini_llm.ops.int4_linear import GEMV_BACKENDS, Int4Linear, gemm_kind
from .ops import TextRotary

PREFIX = "model.language_model."


def model_name(source_name: str) -> str:
    if source_name.startswith(PREFIX):
        return source_name[len(PREFIX):]
    if source_name.startswith("lm_head."):
        return source_name
    raise ValueError(f"Unsupported text checkpoint key: {source_name}")


def checkpoint_name(target_name: str) -> str:
    return target_name if target_name.startswith("lm_head.") else PREFIX + target_name


def local_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing/outside-root checkpoint file: {name}")
    return path


def read_tensor(path: Path, name: str, device, dtype=None) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        value = f.get_tensor(name)
        return value.to(device=device, dtype=dtype or value.dtype, copy=True).contiguous()


def replace_module(model, name, value):
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    if leaf not in parent._modules:
        raise KeyError(name)
    parent._modules[leaf] = value


def load_int4_weights(model, model_dir: str | Path, checkpoint_dir: str | Path, *,
                      device="cuda", linear_backend="cuda", gemm_backend="bn32",
                      expected_quantized_modules: int | None = 401,
                      gemv_backend="baseline"):
    if gemv_backend not in GEMV_BACKENDS:
        raise ValueError(f"Unsupported INT4 GEMV backend: {gemv_backend}")
    model_dir, checkpoint_dir = Path(model_dir), Path(checkpoint_dir)
    index_path = checkpoint_dir / "quantized_index.json"
    index = json.loads(index_path.read_text())
    entries = index["tensors"]
    if expected_quantized_modules is not None and len(entries) != expected_quantized_modules:
        raise ValueError(f"Expected {expected_quantized_modules} packed linears, found {len(entries)}")
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    source_paths = {name: local_file(checkpoint_dir, meta["file"]) for name, meta in entries.items()}
    replacements = []
    for source_name, meta in entries.items():
        if not source_name.endswith(".weight"):
            raise ValueError(f"Not a linear weight: {source_name}")
        target = model_name(source_name)[:-len(".weight")]
        old = model.get_submodule(target)
        if not isinstance(old, nn.Linear) or list(old.weight.shape) != list(meta["shape"]):
            raise ValueError(f"INT4 module or shape mismatch: {source_name}")
        if int(meta["group_size"]) != 128:
            raise ValueError("The production checkpoint must use group_size=128")
        replacements.append((source_name, target, meta, old.bias is not None))
    # Explicit coverage contract: every large Linear, but not GDN's a/b gates.
    if expected_quantized_modules is not None:
        required = {name for name, layer in model.named_modules()
                    if isinstance(layer, nn.Linear)
                    and not name.endswith(("linear_attn.in_proj_a", "linear_attn.in_proj_b"))}
        if required != {target for _, target, _, _ in replacements}:
            raise ValueError("Quantized index does not cover exactly the required large Linear modules")
    loaded = []
    for source_name, target, meta, has_bias in replacements:
        sidecar = source_paths[source_name]
        q = read_tensor(sidecar, meta["qweight"], device)
        scale = read_tensor(sidecar, meta["scale"], device)
        minimum = read_tensor(sidecar, meta["min"], device)
        bias = None
        if has_bias:
            key = source_name[:-len("weight")] + "bias"
            bias = read_tensor(local_file(model_dir, weight_map[key]), key, device, torch.bfloat16)
        layer = Int4Linear(q, scale, minimum, tuple(meta["shape"]), meta["group_size"], bias,
                          backend=linear_backend, gemm_backend=gemm_kind(gemm_backend, target, meta["shape"], meta["group_size"]),
                          gemv_backend=gemv_backend)
        replace_module(model, target, layer)
        loaded.append(target)
    # Remaining params: embedding, norms, conv, A_log/dt_bias, small a/b projections.
    parameter_names = list(dict(model.named_parameters()))
    for name in parameter_names:
        key = checkpoint_name(name)
        if key not in weight_map:
            raise KeyError(f"Missing BF16 source tensor {key}")
        value = read_tensor(local_file(model_dir, weight_map[key]), key, device, torch.bfloat16)
        old = model.get_parameter(name)
        if value.shape != old.shape:
            raise ValueError(f"BF16 parameter shape mismatch: {key}")
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        parent._parameters[leaf] = nn.Parameter(value, requires_grad=False)
    for module in model.modules():
        if isinstance(module, TextRotary):
            module.initialize(device)
    missing = [name for name, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if missing:
        raise RuntimeError(f"Unmaterialized tensors: {missing}")
    model.eval().requires_grad_(False)
    return {"quantized_modules": len(loaded), "unquantized_parameters_loaded": len(parameter_names),
            "checkpoint_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
            "linear_backend": linear_backend, "gemm_backend": gemm_backend,
            "gemv_backend": gemv_backend,
            "model_construction": "meta; tensor-by-tensor assignment, no full BF16 model copy"}
