#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
    printf 'Usage: bash run_gpu.sh OUTPUT_DIR MODEL_DIR FIXED_PROMPT CORPUS\n' >&2
    exit 2
fi
out="$(realpath -m "$1")"
args=(--model "$(realpath "$2")" --prompt-artifact "$(realpath "$3")" --corpus "$(realpath "$4")")
cd "$(dirname "$0")/../.."
python=/workspace/venvs/qwen38-quant/bin/python
test -x "$python"
mkdir "$out"
trap 'echo $? > "$out/exit-status"' EXIT
export PYTHONPATH="$PWD/src"
export TRITON_CACHE_DIR="$out/triton-cache"
nvidia-smi > "$out/environment.log"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU is busy" >&2
    exit 2
fi
sha256sum src/mini_llm/ops/{int4_prefill,int4_linear}.py src/mini_llm/models/qwen3_5/prefill.py \
    experiments/token_rush_p0_prefill/{acceptance,analyze,analyze_trace}.py > "$out/source.sha256"
"$python" -m pytest -q tests/integration_m1m2/test_int4_tensor_core_prefill.py 2>&1 | tee "$out/layout-tests.log"
grep -Eq '^6 passed in ' "$out/layout-tests.log"
driver=experiments/token_rush_p0_prefill/acceptance.py
"$python" -u "$driver" "${args[@]}" --policy mlp-gdn-upper-half --output "$out/ab.json" 2>&1 | tee "$out/ab.log"
"$python" experiments/token_rush_p0_prefill/analyze.py "$out/ab.json" > "$out/verified.json"

nsys --version > "$out/nsys-version.txt"
for arm in control candidate; do
    nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/prefill-$arm" \
        "$python" -u "$driver" "${args[@]}" --policy mlp-gdn-upper-half --lengths 128 \
        --profile "$arm" --output "$out/profile-$arm.json" 2>&1 | tee "$out/nsys-$arm.log"
    nsys export --type=sqlite --output="$out/prefill-$arm.sqlite" "$out/prefill-$arm.nsys-rep"
done
sha256sum "$out"/prefill-*.{sqlite,nsys-rep} > "$out/trace.sha256"
"$python" experiments/token_rush_p0_prefill/analyze_trace.py \
    "$out/prefill-control.sqlite" "$out/prefill-candidate.sqlite" > "$out/trace-summary.json"
