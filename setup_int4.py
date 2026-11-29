"""Build pinned AdaSprint kernels and the separate GEMV candidates.

Use --gemv-only to build all three GEMVs, or --group128-only for the new
candidate when the baseline/warp_reduce extensions are already available.
Use --paged-k8-only to build the SM120 BF16 Decode Attention extension.
"""
import json
import hashlib
import sys
from pathlib import Path
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
manifest_path = ROOT / "csrc/adasprint/SOURCE_MANIFEST.json"
if not manifest_path.is_file():
    raise RuntimeError("Run tools/import_adasprint_kernels.py --source PATH first")
manifest = json.loads(manifest_path.read_text())
modules = {"_int4_gemv": "int4_gemv.cu", "_int4_gemm": "int4_gemm.cu",
           "_int4_bn_tile": "int4_bn_tile.cu"}
# Always check every pinned import, including when building only GEMV.
for filename in modules.values():
    data = (manifest_path.parent / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["files"][filename]["sha256"]:
        raise RuntimeError(f"Kernel source changed: {filename}")

sources = {name: manifest_path.parent / filename for name, filename in modules.items()}
sources["_int4_gemv_warp_reduce"] = ROOT / "csrc/optimized/int4_gemv_warp_reduce.cu"
sources["_int4_gemv_group128"] = ROOT / "csrc/optimized/int4_gemv_group128.cu"
sources["_int4_ordered_bn32"] = ROOT / "csrc/optimized/int4_gemm_ordered_bn32.cu"
sources["_bf16_lm_head_packed"] = ROOT / "csrc/optimized/bf16_lm_head_packed.cu"
lmhead_only = "--lmhead-only" in sys.argv
ordered_only = "--ordered-bn32-only" in sys.argv
gemv_only = "--gemv-only" in sys.argv
group128_only = "--group128-only" in sys.argv
paged_k8_only = "--paged-k8-only" in sys.argv
if sum((gemv_only, group128_only, ordered_only, lmhead_only, paged_k8_only)) > 1:
    raise SystemExit("Choose only one extension build scope")
if paged_k8_only:
    sys.argv.remove("--paged-k8-only")
    sources = {"_paged_attention_k8": ROOT / "csrc/optimized/paged_attention_k8.cu"}
elif lmhead_only:
    sys.argv.remove("--lmhead-only")
    sources = {"_bf16_lm_head_packed": sources["_bf16_lm_head_packed"]}
elif ordered_only:
    sys.argv.remove("--ordered-bn32-only")
    sources = {"_int4_ordered_bn32": sources["_int4_ordered_bn32"]}
elif gemv_only:
    sys.argv.remove("--gemv-only")
    sources = {name: path for name, path in sources.items()
               if name in {"_int4_gemv", "_int4_gemv_warp_reduce", "_int4_gemv_group128"}}
elif group128_only:
    sys.argv.remove("--group128-only")
    sources = {"_int4_gemv_group128": sources["_int4_gemv_group128"]}

setup(
    name="mini-llm-int4-kernels", version="0.1.0",
    package_dir={"": "src"}, packages=find_packages("src"),
    ext_modules=[CUDAExtension(
        name=f"mini_llm.ops.{name}", sources=[str(source)],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"] + (["--ptxas-options=-v"] if name == "_int4_gemv_group128" else [])},
    ) for name, source in sources.items()],
    cmdclass={"build_ext": BuildExtension},
)
