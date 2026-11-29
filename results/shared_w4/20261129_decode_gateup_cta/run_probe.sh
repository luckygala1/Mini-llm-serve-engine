#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash run_probe.sh INTEGRATED_K8_DIRECTORY MODEL_DIRECTORY" >&2
    exit 2
fi

checkout="$(realpath "$1")"
model="$(realpath "$2")"
lab="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$lab/../../.." && pwd)"
python=/workspace/venvs/qwen38-quant/bin/python
export PYTHONPATH="$checkout/src:$repo/results/shared_w4/20261129_decode_mlp_schedule"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=2
run="$repo/gpu_run"
mkdir "$run"
active="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
if [ -n "$active" ]; then
    printf 'GPU OCCUPIED\n%s\n' "$active" >&2
    exit 2
fi
{
    nvidia-smi
    nvcc --version
    "$python" -c 'import sys, torch; assert torch.cuda.get_device_capability() == (12, 0); print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
} | tee "$run/environment.log"
sha256sum "$lab/"{gateup_cta.cu,probe.py,run_probe.sh} > "$run/source.sha256"
"$python" -u "$lab/probe.py" --checkpoint "$model/model.safetensors" --output "$run/probe.json" 2>&1 | tee "$run/probe.log"
candidate="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_so_path"])' "$run/probe.json")"
cuobjdump -res-usage "$candidate" | tee "$run/resources.log"
printf 'GATEUP_CTA_COMPLETE\n'
