#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
    printf 'Usage: bash run_gpu.sh OUTPUT_DIR MODEL_DIR FIXED_PROMPT BASELINE_JSON MICRO_JSON\n' >&2
    exit 2
fi
out="$(realpath -m "$1")"
args=(--model "$(realpath "$2")" --prompt-artifact "$(realpath "$3")" --baseline "$(realpath "$4")" --probe "$(realpath "$5")")
cd "$(dirname "$0")/../.."
python=/workspace/venvs/qwen38-quant/bin/python
test -x "$python"
mkdir "$out"
trap 'echo $? > "$out/exit-status"' EXIT
export PYTHONPATH="$PWD/src"
export TRITON_CACHE_DIR="$out/triton-cache"

gpu_idle() {
    nvidia-smi >> "$out/environment.log"
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
        echo "GPU is busy" >&2
        return 2
    fi
}

gpu_idle
sha256sum src/mini_llm/ops/attention_decode_prepare.py src/mini_llm/attention/fused_gather.py \
    src/mini_llm/models/qwen3_5/model.py experiments/token_rush_p1_paged_kv/*.py > "$out/source.sha256"
sha256sum src/mini_llm/ops/*.so > "$out/extensions.sha256"
"$python" -m pytest -q tests/integration_m1m2/{test_decode_graph,test_engine,test_graph_paged_attention}.py \
    2>&1 | tee "$out/cuda-tests.log"
grep -Eq '^28 passed in ' "$out/cuda-tests.log"
gpu_idle
driver=experiments/token_rush_p1_paged_kv/acceptance.py
"$python" -u "$driver" "${args[@]}" --output "$out/model.json" 2>&1 | tee "$out/model.log"
"$python" - "$out/model.json" <<'PY_GATE'
import json
import sys
with open(sys.argv[1]) as report:
    d = json.load(report)
assert d["complete"] and all(c["numeric_gate"] for c in d["cases"].values())
PY_GATE
gpu_idle
nsys --version > "$out/nsys-version.txt"
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=repeat:2 --sample=none --cpuctxsw=none --output="$out/graph" \
    "$python" -u "$driver" "${args[@]}" --profile --output "$out/profile.json" 2>&1 | tee "$out/profile.log"
shopt -s nullglob
reports=("$out"/*.nsys-rep)
test "${#reports[@]}" = 2
for rep in "${reports[@]}"; do
    nsys export --type=sqlite --output="${rep%.nsys-rep}.sqlite" "$rep"
done
sha256sum "$out"/*.{sqlite,nsys-rep} > "$out/trace.sha256"
"$python" experiments/token_rush_p1_paged_kv/analyze_trace.py "${reports[0]%.nsys-rep}.sqlite" \
    "${reports[1]%.nsys-rep}.sqlite" > "$out/trace-summary.json"
