#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: bash run_model.sh INTEGRATED_K8_DIRECTORY PROBE_RUN_DIRECTORY MODEL_DIRECTORY" >&2
    exit 2
fi

checkout="$(realpath "$1")"
probe="$(realpath "$2")"
model="$(realpath "$3")"
lab="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$lab/../../.." && pwd)"
python=/workspace/venvs/qwen38-quant/bin/python
export PYTHONPATH="$checkout/src:$checkout/benchmark/external_engines:$checkout/gpu_run:$repo/results/shared_w4/20261129_decode_mlp_schedule"
run="$repo/model_run"
mkdir "$run"
active="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
if [ -n "$active" ]; then
    printf 'GPU OCCUPIED\n%s\n' "$active" >&2
    exit 2
fi
sha256sum "$lab/"{model_ab.py,run_model.sh} > "$run/source.sha256"
nvidia-smi > "$run/nvidia-smi.log"
"$python" -u "$lab/model_ab.py" --model "$model" \
    --probe "$probe/probe.json" --baseline "$checkout/gpu_run/mini.json" \
    --prompt-artifact "$checkout/gpu_run/fixed_prompt.pt" --output "$run/model_ab.json" \
    2>&1 | tee "$run/model_ab.log"
