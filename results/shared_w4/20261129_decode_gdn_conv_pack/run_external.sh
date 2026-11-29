#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    printf 'Usage: bash run_external.sh INTEGRATED_CONV_RUN BASE_K8_RUN MODEL\n' >&2
    exit 2
fi
conv="$(realpath "$1")"
k8="$(realpath "$2")"
model="$(realpath "$3")"
out="$(cd "$(dirname "$0")" && pwd)"
baseline="$conv/gpu_run/mini.json"
same="$k8/results/shared_w4/20261129_decode_same_batch"
raw="$conv/results/shared_w4/20261129_decode_paged_k8_integrated/raw_decode.py"
python=/workspace/venvs/qwen38-quant/bin/python
external=/workspace/venvs/ext-compare-lIMQ9Z
export PYTHONPATH="$conv/src:$conv/benchmark/external_engines:$same"
test "$(cat "$conv/exit-status")" = 0
test -r "$baseline"
test -x "$external/vllm/bin/python"
test -x "$external/sglang/bin/python"
sha256sum "$raw" "$same/"{run_sglang.py,sglang_pad.py,compare_decode.py,raw_decode.py,workload.py} > "$out/external-source.sha256"
args=(--model "$model" --prompt-artifact "$k8/gpu_run/fixed_prompt.pt")

gpu_idle() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$apps" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$apps" >&2
        return 2
    fi
    nvidia-smi >> "$out/environment.log"
}

gpu_idle
VLLM_WORKER_MULTIPROC_METHOD=spawn "$external/vllm/bin/python" -u "$raw" vllm "${args[@]}" \
    --history "$baseline" --output "$out/vllm.json" 2>&1 | tee "$out/vllm.log"
echo CONV_PACK_VLLM_COMPLETE
gpu_idle
"$external/sglang/bin/python" -u "$same/run_sglang.py" "${args[@]}" \
    --mini "$baseline" --output "$out/sglang.json" 2>&1 | tee "$out/sglang.log"
echo CONV_PACK_SGLANG_COMPLETE
"$python" "$same/compare_decode.py" "$baseline" "$out/vllm.json" "$out/sglang.json" > "$out/comparison.json"
echo CONV_PACK_THREE_ENGINES_COMPLETE
