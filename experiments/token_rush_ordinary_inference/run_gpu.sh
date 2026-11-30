#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
    printf 'Usage: bash run_gpu.sh OUTPUT_DIR MODEL_DIR FIXED_PROMPT BASELINE_JSON [MINI_OPTIONS]\n' >&2
    exit 2
fi
out="$(realpath -m "$1")"
args=(--model "$(realpath "$2")" --prompt-artifact "$(realpath "$3")")
base="$(realpath "$4")"
shift 4
cd "$(dirname "$0")/../.."
python=/workspace/venvs/qwen38-quant/bin/python
external=/workspace/venvs/ext-compare-lIMQ9Z
same="$PWD/results/shared_w4/20261129_decode_same_batch"
raw="$PWD/results/shared_w4/20261129_decode_paged_k8_integrated/raw_decode.py"
exp=experiments/token_rush_ordinary_inference
for exe in "$python" "$external/vllm/bin/python" "$external/sglang/bin/python"; do
    test -x "$exe"
done
mkdir "$out"
trap 'echo $? > "$out/exit-status"' EXIT
export PYTHONPATH="$PWD/src:$PWD/benchmark/external_engines:$same"
export TRITON_CACHE_DIR="$out/triton-cache"

gpu_idle() {
    nvidia-smi >> "$out/environment.log"
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        echo "GPU is busy" >&2
        return 2
    fi
}

gpu_idle
sha256sum "$raw" "$same"/{run_sglang,sglang_pad,compare_decode,workload}.py \
    "$exp"/*.py src/mini_llm/{models/qwen3_5/model.py,ops/attention_decode_prepare.py,attention/fused_gather.py} \
    src/mini_llm/{attention/paged_k8.py,ops/gdn_inplace_state.py,ops/int4_prefill.py} benchmark/external_engines/run_shared_mini.py \
    > "$out/source.sha256"
sha256sum src/mini_llm/ops/*.so > "$out/extensions.sha256"
"$python" -m pytest -q tests/integration_m1m2/{test_decode_graph,test_engine,test_graph_paged_attention,test_int4_tensor_core_prefill}.py \
    2>&1 | tee "$out/cuda-tests.log"
grep -Eq '^34 passed in ' "$out/cuda-tests.log"
gpu_idle
"$python" -u "$exp/mini_final.py" "${args[@]}" --baseline "$base" --output "$out" "$@" \
    2>&1 | tee "$out/mini.log"
gpu_idle
VLLM_WORKER_MULTIPROC_METHOD=spawn "$external/vllm/bin/python" -u "$raw" vllm "${args[@]}" \
    --history "$out/mini.json" --output "$out/vllm.json" 2>&1 | tee "$out/vllm.log"
gpu_idle
"$external/sglang/bin/python" -u "$same/run_sglang.py" "${args[@]}" --mini "$out/mini.json" \
    --output "$out/sglang.json" 2>&1 | tee "$out/sglang.log"
"$python" "$exp/analyze.py" "$out" > "$out/comparison.json"
