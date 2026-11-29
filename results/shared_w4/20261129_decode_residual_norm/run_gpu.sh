#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
    printf 'Usage: bash run_gpu.sh BASE_ATTENTION BASE_GDN BASE_K8 ATTENTION_PILOT MODEL\n' >&2
    exit 2
fi
base="$(realpath "$1")"
gdn="$(realpath "$2")"
k8="$(realpath "$3")"
pilot="$(realpath "$4")"
model="$(realpath "$5")"
cd "$(dirname "$0")"
out="$PWD"
python=/workspace/venvs/qwen38-quant/bin/python
shared="$gdn/results/shared_w4"
prompt="$k8/gpu_run/fixed_prompt.pt"
baseline="$base/gpu_run/mini.json"
cp -a "$base/src" src
model_file=src/mini_llm/models/qwen3_5/model.py
awk -v model_file="$model_file" '$2 == model_file' "$base/gpu_run/source.sha256" | sha256sum -c -
git apply --check model.patch
git apply model.patch
cp "$pilot/model_ab_attention.py" .
awk '$2 == "model_ab_attention.py"' "$pilot/executed.sha256" | sha256sum -c -
git apply --check driver.patch
git apply driver.patch
sha256sum "$model_file" residual_norm.py model.patch driver.patch probe.py model_ab_attention.py run_gpu.sh > executed.sha256
export PYTHONPATH="$out/src:$base/benchmark/external_engines:$shared/20261129_decode_gdn_ab_stream:$shared/20261129_decode_gateup_cta:$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch"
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
"$python" -u probe.py --output "$out/probe.json" 2>&1 | tee probe.log
if ! "$python" - "$out/probe.json" <<'PY'
import json, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
sys.exit(0 if result["exact"] and result["wins"] >= 8 and result["paired_drop_pct"] > 0 else 1)
PY
then
    echo RESIDUAL_NORM_MICRO_GATE_FAILED
    exit 0
fi

gpu_idle
args=(--model "$model" --prompt-artifact "$prompt" --baseline "$baseline" --probe "$out/probe.json")
"$python" -u model_ab_attention.py "${args[@]}" --output "$out/model.json" 2>&1 | tee model.log
mode="$("$python" - "$out/model.json" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
assert r["complete"]
print(r["selected_mode"] or "")
PY
)"
if [ -z "$mode" ]; then
    echo RESIDUAL_NORM_MODEL_NUMERIC_GATE_FAILED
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
echo RESIDUAL_NORM_COMPLETE
