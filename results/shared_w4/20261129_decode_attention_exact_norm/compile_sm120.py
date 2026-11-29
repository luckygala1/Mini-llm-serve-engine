"""Compile the exact Q/K experiment kernels for SM120 without a CUDA device."""

from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys
from types import ModuleType

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# Host tensor handling is in prepare(). Compiling the @triton.jit bodies does
# not need torch. Install the placeholder only when using a compiler-only image.
TORCH_AVAILABLE = find_spec("torch") is not None
if not TORCH_AVAILABLE:
    sys.modules["torch"] = ModuleType("torch")

from exact_prepare import _prepare, _square_qk


def compile_kernels():
    target = GPUTarget("cuda", 120, 32)
    source = Path(__file__).with_name("exact_prepare.py")
    report = dict(torch_dispatch_exercised=False, torch_runtime_available=TORCH_AVAILABLE,
                  target="sm_120", triton=triton.__version__,
                  source_sha256=sha256(source.read_bytes()).hexdigest(), kernels={})

    def compile_variant(label, fn, types, constants, warps):
        signature = dict(zip(fn.arg_names, types, strict=True))
        # Allocated model/activation rows and scalar statistics are aligned.
        # Calculate the same pointer specialization used by ordinary launches.
        attrs = {(i,): [["tt.divisibility", 16]] for i, dtype in enumerate(types)
                 if dtype.startswith("*")}
        kernel = triton.compile(ASTSource(fn, signature, constexprs=constants, attrs=attrs), target=target,
                                options=dict(num_warps=warps, enable_fp_fusion=False))
        cubin = kernel.asm["cubin"]
        ptx = kernel.asm["ptx"]
        assert ".target sm_120" in ptx and cubin.startswith(b"\x7fELF")
        bf16_casts = Counter(re.findall(r"\bcvt\.[^\s;]*bf16[^\s;]*", ptx))
        report["kernels"][label] = dict(num_warps=warps, shared_bytes=kernel.metadata.shared,
                                        cubin_bytes=len(cubin), cubin_sha256=sha256(cubin).hexdigest(),
                                        ptx_has_rsqrt="rsqrt.approx" in ptx,
                                        ptx_shuffle_ops=ptx.count("shfl.sync"),
                                        ptx_barriers=ptx.count("bar.sync"),
                                        ptx_bf16_casts=dict(sorted(bf16_casts.items())))
        assert any(op.startswith("cvt.rn.bf16") for op in bf16_casts)
        assert not any(op.startswith("cvt.rz.bf16") for op in bf16_casts)

    compile_variant("square_qk", _square_qk, ("*fp32",) * 3, {}, 4)
    prepare_types = ("*fp32",) + ("*bf16",) * 4 + ("*fp32",) * 2 + ("*bf16",) * 4 + ("*fp32",) + ("constexpr",) * 4
    for mode, ordered, warps in (("native_mean", False, 4), ("ordered", True, 1)):
        for diagnostic in (False, True):
            name = f"{mode}_{'diagnostic' if diagnostic else 'timed'}"
            constants = dict(ROTARY=64, ORDERED=ordered, SAVE_STATS=diagnostic, EPS=1e-6)
            compile_variant(name, _prepare, prepare_types, constants, warps)
            assert report["kernels"][name]["ptx_has_rsqrt"]
    return report


if __name__ == "__main__":
    print(json.dumps(compile_kernels(), indent=2, allow_nan=False))
