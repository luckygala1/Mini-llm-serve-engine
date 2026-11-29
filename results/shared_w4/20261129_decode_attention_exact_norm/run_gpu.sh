#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    printf 'Usage: bash run_gpu.sh BASELINE_DIR K8_DIR MODEL_DIR\n' >&2
    exit 2
fi
base="$(realpath "$1")"
k8="$(realpath "$2")"
model="$(realpath "$3")"
cd "$(dirname "$0")"
out="$PWD"
repo="$(realpath ../../..)"
shared="$repo/results/shared_w4"
python=/workspace/venvs/qwen38-quant/bin/python
prompt="$k8/gpu_run/fixed_prompt.pt"
baseline="$base/gpu_run/mini.json"
export PYTHONPATH="$base/src:$repo/benchmark/external_engines:$shared/20261129_decode_gdn_ab_stream:$shared/20261129_decode_gateup_cta:$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch"
export TRITON_CACHE_DIR="$out/triton-cache"

gpu_idle() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$apps" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$apps" >&2
        return 2
    fi
    nvidia-smi >> environment.log
}

gpu_idle
(cd "$k8" && sha256sum -c "$k8/gpu_run/binaries.sha256") > binaries.log
(cd "$base" && sha256sum -c "$base/gpu_run/source.sha256") > baseline-source.log
cmp "$base/src/mini_llm/ops/attention_decode_prepare.py" "$repo/src/mini_llm/ops/attention_decode_prepare.py"
cp "$shared/20261129_decode_attention_prepare/model_ab_attention.py" model_ab_attention.py
git apply --check driver.patch
git apply driver.patch
sha256sum exact_prepare.py model_ab_attention.py probe.py run_gpu.sh \
    "$base/src/mini_llm/ops/attention_decode_prepare.py" "$baseline" > executed.sha256

"$python" -u probe.py --output probe.json 2>&1 | tee probe.log
if ! "$python" - <<'PY_GATE'
import json
import sys
from pathlib import Path

sys.exit(0 if json.loads(Path("probe.json").read_text())["eligible"] else 1)
PY_GATE
then
    echo QK_STATS_MICRO_GATE_FAILED
    exit 0
fi

gpu_idle
args=(--model "$model" --prompt-artifact "$prompt" --baseline "$baseline" --probe "$out/probe.json")
"$python" -u model_ab_attention.py "${args[@]}" --output "$out/model.json" 2>&1 | tee model.log
mode="$("$python" - <<'PY_MODE'
import json
from pathlib import Path

result = json.loads(Path("model.json").read_text())
assert result["complete"]
print(result["selected_mode"] or "")
PY_MODE
)"
if [ -z "$mode" ]; then
    echo QK_STATS_MODEL_GATE_FAILED
    exit 0
fi

gpu_idle
nsys --version > nsys-version.txt
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=repeat:2 --sample=none --cpuctxsw=none --output="$out/graph" \
    "$python" -u model_ab_attention.py "${args[@]}" --profile --mode "$mode" --output "$out/profile.json" \
    2>&1 | tee profile.log
shopt -s nullglob
reports=("$out"/*.nsys-rep)
test "${#reports[@]}" = 2
for report in "${reports[@]}"; do
    nsys export --type=sqlite --output="${report%.nsys-rep}.sqlite" "$report"
done
sha256sum "$out"/*.{nsys-rep,sqlite} > trace.sha256
echo QK_STATS_COMPLETE
