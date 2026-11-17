"""Build the unchanged AdaSprint kernels as namespaced, opt-in extensions."""
import json
import hashlib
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
for filename in modules.values():
    data = (manifest_path.parent / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["files"][filename]["sha256"]:
        raise RuntimeError(f"Kernel source changed: {filename}")
setup(
    name="mini-llm-int4-kernels", version="0.1.0",
    package_dir={"": "src"}, packages=find_packages("src"),
    ext_modules=[CUDAExtension(
        name=f"mini_llm.ops.{name}", sources=[str(manifest_path.parent / filename)],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
    ) for name, filename in modules.items()],
    cmdclass={"build_ext": BuildExtension},
)
