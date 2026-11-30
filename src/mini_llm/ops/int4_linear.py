"""AdaSprint UINT4 g128 Linear adapter. No implicit reference or import fallback."""
from __future__ import annotations

from functools import lru_cache
import importlib

import torch
from torch import nn
from torch.nn import functional as F


TENSOR_CORE_PREFILL_ROWS = (49, 128)


GEMV_BACKENDS = {"baseline": "gemv", "warp_reduce": "gemv_warp_reduce",
                 "mlp_w4": "gemv_warp_reduce", "mlp_lm_w4": "gemv_warp_reduce",
                 "mlp_gdn_w4": "gemv_warp_reduce", "mlp_gdn_out_w4": "gemv_warp_reduce",
                 "mlp_gdn_out_q_w4": "gemv_warp_reduce", "decoder_w4": "gemv_warp_reduce",
                 "decoder_down_vec4": "gemv_warp_reduce", "decoder_mlp_vec4": "gemv_warp_reduce",
                 "decoder_mlp_head_vec4": "gemv_warp_reduce"}


def gemm_kind(backend, name, shape, group_size):
    role = ".".join(name.split(".")[-2:])
    if backend == "ordered_prefill_gdn_ab":
        if role in {"linear_attn.in_proj_a", "linear_attn.in_proj_b"} and group_size == 128 and tuple(shape) == (48, 5120):
            return "ordered_gdn_ab_tiled"
        backend = "ordered_prefill_attention_qo"
    if backend == "ordered_prefill_attention_qo":
        qo_shapes = {"self_attn.q_proj": (12288, 5120), "self_attn.o_proj": (5120, 6144)}
        if group_size == 128 and qo_shapes.get(role) == tuple(shape):
            return "ordered_qo_tiled"
        backend = "ordered_prefill_gate_up64"
    if backend not in {"ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64",
                       "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"}:
        return backend
    # Limit the route to the exact projections measured on the 27B checkpoint.
    shapes = {
        "mlp.gate_proj": (17408, 5120), "mlp.up_proj": (17408, 5120),
        "mlp.down_proj": (5120, 17408), "linear_attn.in_proj_qkv": (10240, 5120),
        "linear_attn.out_proj": (5120, 6144), "linear_attn.in_proj_z": (6144, 5120),
    }
    if group_size != 128 or shapes.get(role) != tuple(shape):
        return "bn32"
    if backend == "ordered_prefill_gate_up64":
        if role in {"mlp.gate_proj", "mlp.up_proj"}:
            return "ordered_gate_up_tiled"
        backend = "ordered_prefill_gdn_out"
    if backend == "ordered_prefill_gdn_out":
        if role == "linear_attn.out_proj":
            return "ordered_out_tiled"
        backend = "ordered_prefill_qkv_tiled"
    if backend == "ordered_prefill_qkv_tiled":
        if role == "linear_attn.in_proj_qkv":
            return "ordered_qkv_tiled"
        backend = "ordered_prefill_down64"
    if backend == "ordered_prefill_down64" and role == "mlp.down_proj":
        return "ordered_down_tiled"
    if backend in {"ordered_prefill_tiled", "ordered_prefill_down64"} and role.startswith("mlp."):
        return "ordered_mlp_tiled"
    return "ordered_bn32"


def gemm_kernel_for_rows(backend, rows):
    if backend == "ordered_gdn_ab_tiled":
        return "ordered_gdn_ab" if 2 <= rows <= 128 else "bn32"
    if backend == "ordered_qo_tiled":
        if 97 <= rows <= 128:
            return "ordered_bm64_bn32"
        return "ordered_bm32_bn32" if 49 <= rows <= 96 else "bn32"
    if backend == "ordered_qkv_tiled":
        use_bm32 = 49 <= rows <= 64 or 81 <= rows <= 128
        return "ordered_bm32_bn32" if use_bm32 else "ordered_bn32"
    if backend in {"ordered_down_tiled", "ordered_gate_up_tiled"} and 97 <= rows <= 128:
        return "ordered_bm64_bn32"
    if backend in {"ordered_mlp_tiled", "ordered_down_tiled", "ordered_out_tiled", "ordered_gate_up_tiled"}:
        return "ordered_bm32_bn32" if 49 <= rows <= 128 else "ordered_bn32"
    return backend


def gemv_kind(backend, n, k, group_size):
    if backend == "decoder_mlp_head_vec4":
        if group_size == 128 and (n, k) == (248320, 5120):
            return "gemv_group128_vec4"
        backend = "decoder_mlp_vec4"
    if backend == "decoder_mlp_vec4":
        if group_size == 128 and (n, k) == (17408, 5120):
            return "gemv_group128_vec4"
        backend = "decoder_down_vec4"
    if backend == "decoder_down_vec4":
        if group_size == 128 and (n, k) == (5120, 17408):
            return "gemv_group128_vec4"
        backend = "decoder_w4"
    if backend == "decoder_w4":
        if group_size == 128 and (n, k) == (1024, 5120):
            return "gemv_group128_w4"
        backend = "mlp_gdn_out_q_w4"
    if backend == "mlp_gdn_out_q_w4":
        if group_size == 128 and (n, k) == (12288, 5120):
            return "gemv_group128_w4"
        backend = "mlp_gdn_out_w4"
    if backend == "mlp_gdn_out_w4":
        if group_size == 128 and (n, k) == (5120, 6144):
            return "gemv_group128_w4"
        backend = "mlp_gdn_w4"
    if backend == "mlp_gdn_w4" and group_size == 128 and (n, k) in {(10240, 5120), (6144, 5120)}:
        return "gemv_group128_w4"
    if backend == "mlp_lm_w4" and group_size == 128 and (n, k) == (248320, 5120):
        return "gemv_group128_w4"
    if backend in {"mlp_w4", "mlp_lm_w4", "mlp_gdn_w4"} and group_size == 128 and (n, k) in {(17408, 5120), (5120, 17408)}:
        return "gemv_group128_w4"
    return GEMV_BACKENDS[backend]


@lru_cache(maxsize=None)
def extension(kind: str):
    names = {
        "gemv": ("mini_llm.ops._int4_gemv", "int4_gemv"),
        "gemv_warp_reduce": ("mini_llm.ops._int4_gemv_warp_reduce", "int4_gemv_warp_reduce"),
        # Operator experiment only; not exposed through GEMV_BACKENDS yet.
        "gemv_group128_vec4": ("mini_llm.ops._int4_gemv_group128", "int4_gemv_group128_vec4"),
        "gemv_group128_vec4_symmetric": (
            "mini_llm.ops._int4_gemv_group128", "int4_gemv_group128_vec4_symmetric"),
        "gemv_group128_vec4_symmetric_rowpair": (
            "mini_llm.ops._int4_gemv_group128", "int4_gemv_symmetric_rowpair"),
        "gemv_group128_vec4_paired_gate_up": (
            "mini_llm.ops._int4_gemv_group128", "int4_gemv_adjacent_rows"),
        "gemv_group128_vec4_paired_down": (
            "mini_llm.ops._int4_gemv_group128", "int4_gemv_symmetric_vec4_pairloads"),
        "gemv_group128_gdn_lane": ("mini_llm.ops._int4_gemv_group128", "lane_pack_symmetric_w4"),
        "gemv_group128_gdn_lane_pair": ("mini_llm.ops._int4_gemv_group128", "lane_pack_pair_w4"),
        **{f"{kind}_{layout}": ("mini_llm.ops._int4_ordered_bn32", f"{kind}_{layout}")
           for kind in ("ordered_bn32", "ordered_bm32_bn32")
           for layout in ("gdn_lane", "gdn_lane_pair")},
        "gemv_group128_warp_row": ("mini_llm.ops._int4_gemv_group128", "int4_gemv_group128_warp_row"),
        "gemv_group128": ("mini_llm.ops._int4_gemv_group128", "int4_gemv_group128"),
        **{f"gemv_group128_w{warps}": ("mini_llm.ops._int4_gemv_group128", f"int4_gemv_group128_w{warps}")
           for warps in (4, 8, 16)},
        "baseline": ("mini_llm.ops._int4_gemm", "int4_gemm"),
        "ordered_gdn_ab": ("mini_llm.ops._int4_ordered_bn32", "ordered_gdn_ab"),
        "ordered_bm64_bn32": ("mini_llm.ops._int4_ordered_bn32", "ordered_bm64_bn32"),
        "ordered_bm32_bn32": ("mini_llm.ops._int4_ordered_bn32", "ordered_bm32_bn32"),
        "ordered_bn32": ("mini_llm.ops._int4_ordered_bn32", "ordered_bn32"),
        **{f"{kind}_{layout}": ("mini_llm.ops._int4_ordered_bn32", f"{kind}_{layout}")
           for kind in ("ordered_bn32", "ordered_bm32_bn32", "ordered_bm64_bn32")
           for layout in ("paired_down", "paired_gate_up")},
        "bn32": ("mini_llm.ops._int4_bn_tile", "int4_gemm_bn32"),
    }
    if kind not in names:
        raise ValueError(f"Unknown CUDA implementation: {kind}")
    module, symbol = names[kind]
    try:
        result = getattr(importlib.import_module(module), symbol)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Missing {module}.{symbol}; run tools/import_adasprint_kernels.py, then "
            "python setup_int4.py build_ext --inplace in this repository. "
            "No dequantization fallback was used."
        ) from exc
    return result


class Int4Linear(nn.Module):
    """Asymmetric UINT4, low nibble = even K, BF16 scales/minima.

    CUDA mode dispatches by flattened row count, not by a 'prefill' flag.
    Reference mode exists for explicit CPU tests only; it is not a fast backend.
    Baseline kernels remain pinned AdaSprint imports. The warp_reduce GEMV is
    an explicit candidate with a different FP32 reduction order. Choose it
    before Graph capture; changing a Python backend cannot change a live graph.
    """
    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor,
                 minimum: torch.Tensor, shape: tuple[int, int], group_size: int = 128,
                 bias: torch.Tensor | None = None, *, backend: str = "cuda",
                 gemm_backend: str = "bn32", gemv_backend: str = "baseline",
                 symmetric_vec4: bool = False, paired_down: bool = False, paired_gate_up: bool = False,
                 gdn_lane_layout: str | None = None):
        super().__init__()
        self.out_features, self.in_features = map(int, shape)
        self.group_size = int(group_size)
        if backend not in {"cuda", "reference"} or gemm_backend not in {"baseline", "bn32", "ordered_bn32", "ordered_mlp_tiled", "ordered_down_tiled", "ordered_qkv_tiled", "ordered_out_tiled", "ordered_gate_up_tiled", "ordered_qo_tiled", "ordered_gdn_ab_tiled"}:
            raise ValueError("Unsupported INT4 backend")
        if gemv_backend not in GEMV_BACKENDS:
            raise ValueError(f"Unsupported INT4 GEMV backend: {gemv_backend}")
        n, k, g = self.out_features, self.in_features, self.group_size
        if min(n, k, g) <= 0 or k % 2 or k % g:
            raise ValueError("Model adapter requires positive dimensions, even K and complete groups")
        if tuple(qweight.shape) != (n, k // 2) or qweight.dtype != torch.uint8:
            raise ValueError("Expected packed UINT8 [N,K/2]")
        for name, value in (("scale", scale), ("minimum", minimum)):
            if value.shape != (n, k // g) or value.dtype != torch.bfloat16:
                raise ValueError(f"{name} must be BF16 [N,K/group_size]")
            if value.device != qweight.device:
                raise ValueError("Packed weights and group parameters must share device")
        if bias is not None and (bias.shape != (n,) or bias.device != qweight.device):
            raise ValueError("Bias shape/device mismatch")
        self.backend, self.gemm_backend = backend, gemm_backend
        if gemm_backend in {"ordered_mlp_tiled", "ordered_down_tiled", "ordered_qkv_tiled", "ordered_out_tiled", "ordered_gate_up_tiled", "ordered_qo_tiled", "ordered_gdn_ab_tiled"} and qweight.is_cuda and torch.cuda.get_device_capability(qweight.device) != (12, 0):
            self.gemm_backend = "bn32" if gemm_backend in {"ordered_qo_tiled", "ordered_gdn_ab_tiled"} else "ordered_bn32"
        self.gemv_backend = gemv_backend
        if symmetric_vec4:
            if (backend != "cuda" or not qweight.is_cuda
                    or torch.cuda.get_device_capability(qweight.device) != (12, 0)
                    or gemv_kind(gemv_backend, n, k, g) != "gemv_group128_vec4"):
                raise ValueError("Symmetric Vec4 requires an eligible CUDA GEMV on SM120")
            exact_min = -8.0 * scale.float()
            if not torch.isfinite(exact_min).all() or not torch.equal(minimum.float(), exact_min):
                raise ValueError("Symmetric Vec4 requires minimum == -8 * scale exactly")
            extension("gemv_group128_vec4_symmetric")
        if paired_down:
            if not symmetric_vec4 or (n, k) != (5120, 17408) or self.gemm_backend != "ordered_down_tiled":
                raise ValueError("Paired down requires symmetric Vec4 and ordered down GEMM")
            extension("gemv_group128_vec4_paired_down")
            for rows in (2, 49, 97):
                extension(gemm_kernel_for_rows(self.gemm_backend, rows) + "_paired_down")
            # Match one uint32 read per lane across each pair of warp rounds.
            rounds = k // 1024
            qweight = qweight.reshape(n, rounds, 2, 4, 32, 2).permute(0, 1, 3, 4, 2, 5)
            qweight = qweight.contiguous().view(n, k // 2)
        if paired_gate_up:
            if not symmetric_vec4 or (n, k) != (17408, 5120) or self.gemm_backend != "ordered_gate_up_tiled":
                raise ValueError("Paired gate/up requires symmetric Vec4 and ordered gate/up GEMM")
            extension("gemv_group128_vec4_paired_gate_up")
            for rows in (2, 49, 97):
                extension(gemm_kernel_for_rows(self.gemm_backend, rows) + "_paired_gate_up")
            qweight = qweight.reshape(n // 2, 2, k // 4, 2).permute(0, 2, 1, 3)
            qweight = qweight.contiguous().view(n, k // 2)
        if gdn_lane_layout is not None:
            shape_ok = (
                gdn_lane_layout == "gdn_lane_pair"
                and ((n, k, self.gemm_backend) == (10240, 5120, "ordered_qkv_tiled")
                     or (n, k, self.gemm_backend) == (6144, 5120, "ordered_bn32"))
                or gdn_lane_layout == "gdn_lane"
                and (n, k, self.gemm_backend) == (5120, 6144, "ordered_out_tiled")
            )
            if (not shape_ok or symmetric_vec4 or backend != "cuda" or not qweight.is_cuda
                    or torch.cuda.get_device_capability(qweight.device) != (12, 0)
                    or gemv_kind(gemv_backend, n, k, g) != "gemv_group128_w4"):
                raise ValueError("GDN lane layout requires the measured SM120 g128 W4 and ordered GEMM route")
            exact_min = -8.0 * scale.float()
            if not torch.isfinite(exact_min).all() or not torch.equal(minimum.float(), exact_min):
                raise ValueError("GDN lane layout requires minimum == -8 * scale exactly")
            extension("gemv_group128_" + gdn_lane_layout)
            for kind in {gemm_kernel_for_rows(self.gemm_backend, rows) for rows in (2, 50)}:
                extension(kind + "_" + gdn_lane_layout)
            groups = k // 128
            if gdn_lane_layout == "gdn_lane_pair":
                qweight = qweight.reshape(n // 2, 2, groups, 2, 32).permute(0, 2, 4, 1, 3)
            else:
                qweight = qweight.reshape(n, groups, 2, 32).transpose(2, 3)
            qweight = qweight.contiguous().view(n, k // 2)
        self.gdn_lane_layout = gdn_lane_layout
        self.paired_gate_up = paired_gate_up
        self.paired_down = paired_down
        self.symmetric_vec4 = symmetric_vec4
        self.register_buffer("qweight", qweight.detach().contiguous())
        self.register_buffer("scale", scale.detach().contiguous())
        self.register_buffer("minimum", minimum.detach().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().contiguous())
        # Python diagnostics: not valid as replay kernel counters.
        self.gemv_calls = self.gemm_calls = self.reference_calls = 0
        self.tensor_core_prefill_enabled = False
        self.tensor_core_prefill_calls = 0

    def packed_layout(self):
        if self.gdn_lane_layout is not None:
            return self.gdn_lane_layout
        if self.paired_gate_up:
            return "paired_gate_up"
        if self.paired_down:
            return "paired_down"
        return "row_major"

    def decode_gemv_kind(self):
        if self.gdn_lane_layout is not None:
            return "gemv_group128_" + self.gdn_lane_layout
        if self.paired_gate_up:
            return "gemv_group128_vec4_paired_gate_up"
        if self.paired_down:
            return "gemv_group128_vec4_paired_down"
        if self.symmetric_vec4:
            return "gemv_group128_vec4_symmetric"
        return gemv_kind(self.gemv_backend, self.out_features, self.in_features, self.group_size)

    def dequantize(self) -> torch.Tensor:
        q = torch.empty((self.out_features, self.in_features),
                        dtype=torch.uint8, device=self.qweight.device)
        packed = self.qweight
        if self.paired_down:
            n, k = self.out_features, self.in_features
            packed = packed.reshape(n, k // 1024, 4, 32, 2, 2).permute(0, 1, 4, 2, 3, 5)
            packed = packed.contiguous().view(n, k // 2)
        if self.paired_gate_up:
            n, k = self.out_features, self.in_features
            packed = packed.reshape(n // 2, k // 4, 2, 2).permute(0, 2, 1, 3)
            packed = packed.contiguous().view(n, k // 2)
        if self.gdn_lane_layout is not None:
            n, k = self.out_features, self.in_features
            groups = k // 128
            if self.gdn_lane_layout == "gdn_lane_pair":
                packed = packed.reshape(n // 2, groups, 32, 2, 2).permute(0, 3, 1, 4, 2)
            else:
                packed = packed.reshape(n, groups, 32, 2).transpose(2, 3)
            packed = packed.contiguous().view(n, k // 2)
        q[:, 0::2] = packed & 15
        q[:, 1::2] = packed >> 4
        q = q.reshape(self.out_features, -1, self.group_size).float()
        return (q * self.scale.float().unsqueeze(-1)
                + self.minimum.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor, *, raw_gemv: bool = False) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features or x.numel() == 0:
            raise ValueError("Linear expects a nonempty input with last dimension K")
        if x.device != self.qweight.device:
            raise ValueError("Input/weight devices differ")
        if x.dtype != torch.bfloat16:
            raise ValueError("This adapter preserves the AdaSprint BF16 activation contract")
        if self.scale.dtype != torch.bfloat16 or self.minimum.dtype != torch.bfloat16:
            raise ValueError("Do not cast INT4 group parameters away from BF16")
        flat = x.reshape(-1, self.in_features).contiguous()
        single = flat.shape[0] == 1
        if raw_gemv and (not single or self.backend != "cuda"):
            raise ValueError("FP32 GEMV output requires a single CUDA projection")
        if self.backend == "reference":
            self.reference_calls += 1
            weight = self.dequantize()
            # GEMV does not round dequantized W to BF16; GEMM does.
            if not single:
                weight = weight.bfloat16().float()
            y = F.linear(flat.float(), weight)
            if not single:
                y = y.bfloat16()
        elif self.tensor_core_prefill_enabled and TENSOR_CORE_PREFILL_ROWS[0] <= flat.shape[0] <= TENSOR_CORE_PREFILL_ROWS[1]:
            from mini_llm.ops.int4_prefill import linear

            y = linear(flat, self.qweight, self.scale, self.minimum, self.packed_layout())
            self.gemm_calls += 1
            self.tensor_core_prefill_calls += 1
        else:
            if not x.is_cuda:
                raise ValueError("CUDA backend requires CUDA tensors; use reference explicitly for CPU tests")
            kind = (self.decode_gemv_kind()
                    if single else gemm_kernel_for_rows(self.gemm_backend, flat.shape[0]))
            if not single:
                if self.paired_down:
                    kind += "_paired_down"
                elif self.paired_gate_up:
                    kind += "_paired_gate_up"
                elif self.gdn_lane_layout is not None:
                    kind += "_" + self.gdn_lane_layout
            fn = extension(kind)
            y = fn(self.qweight, self.scale, self.minimum,
                   flat.reshape(-1) if single else flat, self.group_size)
            if single:
                self.gemv_calls += 1
            else:
                self.gemm_calls += 1
        if single:
            y = y.reshape(1, self.out_features)
            if self.bias is not None:
                y = y + self.bias.float()
            if not raw_gemv:
                y = y.to(x.dtype)
        elif self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*x.shape[:-1], self.out_features)
