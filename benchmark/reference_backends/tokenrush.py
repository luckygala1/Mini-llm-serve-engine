"""Read-only adapter for a pinned Token Rush Triton GEMV source file.

The source is prepared explicitly by tools/prepare_tokenrush_reference.py.
Only its GEMV imports, configuration lists and original function ASTs execute;
the upstream module's default-backend/Marlin initialization does not execute.
Triton receives the verified original file text and line numbers for inspection.
This is an operator reference, not a reproduction of the complete engine.
"""
from __future__ import annotations

import ast
import hashlib
import linecache
import operator
from pathlib import Path
import sys
from types import ModuleType


UPSTREAM_REPOSITORY = "zyhector/token-rush"
UPSTREAM_COMMIT = "b592bc6d91f0ea925b6a0179cbe65d1362b96381"
UPSTREAM_PATH = "tokenrush/quant.py"
UPSTREAM_BLOB_SHA = "5555e9aeaa83459a5dda82315662ba171a7986a1"
UPSTREAM_SHA256 = "96d9bb89915c41c3611d2fa039b2f15a63ca88ecb0fad392df5e59b551ee2182"
UPSTREAM_URL = (
    f"https://raw.githubusercontent.com/{UPSTREAM_REPOSITORY}/"
    f"{UPSTREAM_COMMIT}/{UPSTREAM_PATH}"
)
DEFAULT_REFERENCE_SOURCE = (
    Path(__file__).resolve().parents[2] / ".references" / "tokenrush"
    / UPSTREAM_COMMIT / "quant.py"
)

_IMPORTS = {("torch", None), ("triton", None), ("triton.language", "tl")}
_CONFIGS = {"_GEMV_CONFIGS", "_SPLITK_CONFIGS"}
_FUNCTIONS = {
    "_int4_gemv_kernel", "int4_gemv",
    "_int4_gemv_splitk_kernel", "int4_gemv_splitk",
}


def verify_source(path: Path) -> bytes:
    """Return verified upstream bytes without importing torch or Triton."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Token Rush reference source is missing: {path}. "
            "Run python tools/prepare_tokenrush_reference.py explicitly first; "
            "the benchmark never downloads source automatically."
        ) from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != UPSTREAM_SHA256:
        raise ValueError(
            f"Token Rush reference SHA256 mismatch for {path}: "
            f"expected {UPSTREAM_SHA256}, got {actual}. "
            "No modified source or fallback was loaded."
        )
    return data


def _selected_ast(text: str, filename: str) -> ast.Module:
    """Select exact original nodes; never rewrite kernels or tuning configs."""
    original = ast.parse(text, filename=filename)
    selected = []
    imports, configs, functions = set(), set(), set()
    for node in original.body:
        if isinstance(node, ast.Import) and len(node.names) == 1:
            alias = node.names[0]
            key = (alias.name, alias.asname)
            if key in _IMPORTS:
                imports.add(key)
                selected.append(node)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in _CONFIGS):
            configs.add(node.targets[0].id)
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
            functions.add(node.name)
            selected.append(node)
    if imports != _IMPORTS or configs != _CONFIGS or functions != _FUNCTIONS:
        raise RuntimeError("Pinned Token Rush source lacks the required GEMV AST nodes")
    return ast.Module(body=selected, type_ignores=[])


def _load_gemv_module(source: Path) -> ModuleType:
    data = verify_source(source)
    text = data.decode("utf-8")
    filename = str(source)
    tree = _selected_ast(text, filename)
    suffix = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
    name = f"_mini_llm_tokenrush_gemv_{UPSTREAM_COMMIT[:12]}_{suffix}"
    module = ModuleType(name)
    module.__file__ = filename
    module.__package__ = ""
    # A None mtime keeps inspect.getsource on the exact SHA-verified bytes.
    # Original line numbers and co_filename survive the AST selection.
    linecache.cache[filename] = (
        len(data), None, text.splitlines(keepends=True), filename,
    )
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        # Do not inherit this adapter's future-annotations flag: upstream's
        # tl.constexpr annotations must retain their original evaluation.
        exec(compile(tree, filename, "exec", dont_inherit=True), module.__dict__)
    except ImportError as exc:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise RuntimeError(
            "The Token Rush reference requires the CUDA environment's torch and "
            "Triton packages. No backend fallback was used."
        ) from exc
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def validate_inputs(q, scale, minimum, x, group) -> tuple[int, int]:
    """Validate shape/dtype first, then require CUDA; no copies or fallback.

    The upstream candidate list includes BLOCK_K=1024 and its GEMV has no K
    tail mask. Restrict K accordingly, including for the optional split path.
    This function can report unsupported shapes using CPU tensors.
    """
    import torch

    tensors = {"q": q, "scale": scale, "minimum": minimum, "x": x}
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    try:
        group_value = operator.index(group)
    except TypeError as exc:
        raise ValueError("Token Rush reference requires integer group_size=128") from exc
    if isinstance(group, bool) or group_value != 128:
        raise ValueError("Token Rush reference requires group_size=128")
    if q.ndim != 2 or x.ndim != 1:
        raise ValueError("Token Rush reference expects q[N,K/2] and x[K]")
    n, k = q.shape[0], x.numel()
    if n <= 0 or k <= 0 or k % 1024:
        raise ValueError(
            "Token Rush reference requires positive N and K divisible by 1024; "
            "the original GEMV does not mask a K tail"
        )
    if tuple(q.shape) != (n, k // 2) or q.dtype != torch.uint8:
        raise ValueError("q must be contiguous UINT8 [N,K/2]")
    if x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [K]")
    for name, tensor in (("scale", scale), ("minimum", minimum)):
        if tuple(tensor.shape) != (n, k // 128) or tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16 [N,K/128]")
    if any(tensor.device != q.device for tensor in tensors.values()):
        raise ValueError("All Token Rush reference inputs must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors.values()):
        raise ValueError("All Token Rush reference inputs must be contiguous")
    if not q.is_cuda:
        raise RuntimeError("Token Rush reference requires CUDA tensors; no CPU fallback is available")
    return int(n), int(k)


def _config_metadata(config) -> dict | None:
    if config is None:
        return None
    result = {"kwargs": dict(getattr(config, "kwargs", {}))}
    for name in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
        value = getattr(config, name, None)
        if value is not None:
            result[name] = value
    return result


class TokenRushReference:
    """Pinned operator reference returning BF16[N] on the current CUDA stream.

    split_k=4 includes torch.sum over FP32 partials and conversion to BF16 in
    this callable. It does not reproduce Token Rush's fused Add+RMSNorm path.
    Constructing the adapter checks the source only; Triton loads lazily.
    """

    def __init__(self, source: Path, split_k: int = 1):
        try:
            split_value = operator.index(split_k)
        except TypeError as exc:
            raise ValueError("Token Rush reference requires integer split_k=1 or 4") from exc
        if isinstance(split_k, bool) or split_value not in (1, 4):
            raise ValueError("Token Rush reference supports split_k=1 or split_k=4")
        self.source = Path(source).expanduser().resolve()
        verify_source(self.source)
        self.split_k = int(split_value)
        self._module = None
        self._prepared = {}

    def __call__(self, q, scale, minimum, x, group):
        import torch

        n, k = validate_inputs(q, scale, minimum, x, group)
        key = (str(q.device), n, k)
        with torch.cuda.device(q.device):
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and key not in self._prepared:
                raise RuntimeError(
                    "Call TokenRushReference.prepare(inputs) outside CUDA Graph "
                    "capture for this device and shape before capture"
                )
            if self._module is None:
                self._module = _load_gemv_module(self.source)
            if self.split_k == 1:
                output = self._module.int4_gemv(x.view(1, k), q, scale, minimum).view(n)
                kernel = self._module._int4_gemv_kernel
            else:
                partials = self._module.int4_gemv_splitk(
                    x.view(1, k), q, scale, minimum, self.split_k,
                )
                # These operations are deliberately inside the timed callable.
                output = partials.sum(dim=0).to(torch.bfloat16)
                kernel = self._module._int4_gemv_splitk_kernel
            if not capturing:
                self._prepared[key] = {
                    "device": str(q.device), "N": n, "K": k,
                    "selected_config": _config_metadata(getattr(kernel, "best_config", None)),
                }
            return output

    def prepare(self, inputs):
        """Finish original eager JIT/autotune before correctness/capture timing."""
        import torch

        validate_inputs(*inputs)
        with torch.cuda.device(inputs[0].device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Token Rush prepare must run outside CUDA Graph capture")
            output = self(*inputs)
            torch.cuda.current_stream().synchronize()
        return output

    def metadata(self) -> dict:
        """Return JSON metadata without CUDA calls or implicit dependency imports."""
        triton_version = None
        if self._module is not None:
            triton_version = str(getattr(self._module.triton, "__version__", "unknown"))
        return {
            "repository": UPSTREAM_REPOSITORY,
            "commit": UPSTREAM_COMMIT,
            "upstream_path": UPSTREAM_PATH,
            "blob_sha": UPSTREAM_BLOB_SHA,
            "source_path": str(self.source),
            "source_sha256": UPSTREAM_SHA256,
            "source_verified": True,
            "loader": "original GEMV AST/configs only; no QLinear or Marlin initialization",
            "triton_version": triton_version,
            "variant": ("original_triton_full_k" if self.split_k == 1
                        else "original_triton_split_k4_standalone_reduction"),
            "split_k": self.split_k,
            "output_contract": "BF16[N], no bias",
            "standalone_reduction_in_timing": self.split_k > 1,
            "reduction": (None if self.split_k == 1
                          else "FP32 partials.sum(dim=0), then BF16 conversion inside callable"),
            "fused_add_rmsnorm": False,
            "original_autotune_configs_unchanged": True,
            "prepared_shapes": list(self._prepared.values()),
            "scope": "operator reference only; not complete Token Rush engine reproduction",
        }
