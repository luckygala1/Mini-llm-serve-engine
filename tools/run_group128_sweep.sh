#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venvs/qwen38-quant/bin/python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results/int4_gemv_group128_sweep
run=$(mktemp -d "results/int4_gemv_group128_sweep/$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
echo "Results in $PWD/$run"
exec > >(tee "$run/run.log") 2>&1
git rev-parse HEAD
nvidia-smi
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]] || { echo "GPU busy: $pids"; exit 1; }
"$PY" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); assert torch.cuda.get_device_capability() == (12, 0)'
nvcc --version
scope=--group128-only
if ! "$PY" -c "from mini_llm.ops.int4_linear import extension; extension('gemv_warp_reduce')"; then
    scope=--gemv-only
fi
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 "$PY" setup_int4.py "$scope" build_ext --inplace 2>&1 | tee "$run/build.log"
"$PY" -m pytest -q tests/integration_m1m2/test_cuda_int4_gemv_group128.py --junitxml="$run/tests.xml"
"$PY" - "$run/tests.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall(".//testcase")
if len(cases) != 20 or any(c.find(tag) is not None for c in cases for tag in ("failure", "error", "skipped")):
    sys.exit("Expected all 20 CUDA checks to run and pass")
PY
"$PY" benchmark/benchmark_int4_gemv.py --backend group128_sweep --case all --output-contract fp32 \
    --weight-copies 9 --graph-calls 36 --replays 8 --pairs 5 --output "$run/benchmark_fp32.json"
"$PY" tools/validate_group128_sweep.py "$run/benchmark_fp32.json" | tee "$run/summary.txt"
