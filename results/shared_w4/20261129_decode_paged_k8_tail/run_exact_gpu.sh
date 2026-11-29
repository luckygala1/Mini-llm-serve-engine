#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: bash run_exact_gpu.sh BASELINE_GPU_DIRECTORY EXPERIMENT_OUTPUT_DIRECTORY MODEL_DIRECTORY" >&2
    exit 2
fi

baseline_dir="$(realpath "$1")"
output_dir="$(realpath "$2")"
model_dir="$(realpath "$3")"
lab_dir="$(cd "$(dirname "$0")" && pwd)"
results_root="$(cd "$lab_dir/.." && pwd)"
acceptance_dir="$results_root/20261129_decode_paged_k8_acceptance"
python_exec=/workspace/venvs/qwen38-quant/bin/python
library="$baseline_dir/attention-mma-k8.XOxZ2W/mma_k8.so"
baseline_json="$baseline_dir/mini.json"
prior_json="$baseline_dir/attention-k8-model-20261129-957fc92/model.json"
diagnosis_json="$baseline_dir/attention-k8-tail-20261129-50526de/tail.json"
export PYTHONPATH="$baseline_dir/src:$baseline_dir/benchmark/external_engines:$baseline_dir:$lab_dir:$acceptance_dir"
export PYTHONPATH="$PYTHONPATH:$results_root/20261128_decode_split_paged_teacher:$results_root/20261128_raw_decode_baseline"
export PYTHONPATH="$PYTHONPATH:$baseline_dir/attention-stages.2LIQTb:$baseline_dir/attention-recovery.592nJf:$baseline_dir/attention-parallel.ASeDzo"

test -x "$python_exec"
test -r "$library"
test -r "$prior_json"
test -r "$diagnosis_json"
test ! -e "$output_dir/model.json"
nvidia-smi
compute_apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
if [ -n "$compute_apps" ]; then
    printf 'GPU OCCUPIED\n%s\n' "$compute_apps"
    exit 2
fi

sha256sum "$library" "$baseline_json" "$prior_json" "$diagnosis_json" "$lab_dir/"*.py \
    "$acceptance_dir/"{epilogue_probe.py,model_acceptance.py} > "$output_dir/source.sha256"
"$python_exec" -u "$lab_dir/exact_model.py" \
    --library "$library" --model "$model_dir" --baseline "$baseline_json" \
    --prior "$prior_json" --tail "$diagnosis_json" --output "$output_dir/model.json"
