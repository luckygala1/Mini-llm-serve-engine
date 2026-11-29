#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    printf 'Usage: bash run_gpu.sh INTEGRATED_GDN_RUN INTEGRATED_K8_RUN MODEL_DIRECTORY [VALIDATED_PROBE_RUN]\n' >&2
    exit 2
fi
base="$(realpath "$1")"
k8="$(realpath "$2")"
model="$(realpath "$3")"
lab="$(cd "$(dirname "$0")" && pwd)"
cd "$lab"
python=/workspace/venvs/qwen38-quant/bin/python
test ! -e src
test -r "$base/gpu_run/mini.json"
test -r "$k8/gpu_run/fixed_prompt.pt"
cp -a "$base/src" src
baseline_model_hash=f149ddbe82ded3d60c0f50fb10e16ddb75c9f1ab6538e101fffa637edeee5f48
printf '%s  %s\n' "$baseline_model_hash" src/mini_llm/models/qwen3_5/model.py | sha256sum -c -
git apply --check model.patch
git apply model.patch
sha256sum conv_pack.py probe.py model_ab_conv.py model.patch run_gpu.sh src/mini_llm/models/qwen3_5/model.py > executed.sha256
shared="$base/results/shared_w4"
export PYTHONPATH="$lab/src:$base/benchmark/external_engines:$shared/20261129_decode_gdn_ab_stream:$shared/20261129_decode_gateup_cta:$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch"
export TRITON_CACHE_DIR="$lab/triton-cache"

gpu_idle() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$apps" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$apps" >&2
        return 2
    fi
    nvidia-smi >> environment.log
}
if [ "$#" -eq 4 ]; then
    probe_run="$(realpath "$4")"
    cmp "$probe_run/conv_pack.py" conv_pack.py
    cmp "$probe_run/probe.py" probe.py
    cp "$probe_run/probe.json" "$probe_run/probe.log" .
    printf '%s\n' "$probe_run" > probe-source.txt
else
    gpu_idle
    "$python" -u probe.py --output "$lab/probe.json" 2>&1 | tee probe.log
fi
if ! "$python" - "$lab/probe.json" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
sys.exit(0 if report["exact"] and report["wins"] >= 8 and report["paired_drop_pct"] > 0 else 1)
PY
then
    echo CONV_PACK_MICRO_GATE_FAILED
    exit 0
fi

gpu_idle
model_args=(--model "$model" --prompt-artifact "$k8/gpu_run/fixed_prompt.pt" \
    --baseline "$base/gpu_run/mini.json" --probe "$lab/probe.json")
"$python" -u model_ab_conv.py "${model_args[@]}" --output "$lab/model.json" 2>&1 | tee model.log
if ! "$python" - "$lab/model.json" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
sys.exit(0 if report["complete"] and report["numeric_gate"] else 1)
PY
then
    echo CONV_PACK_MODEL_NUMERIC_GATE_FAILED
    exit 0
fi

gpu_idle
nsys --version > nsys-version.txt
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=repeat:2 --sample=none --cpuctxsw=none --output="$lab/graph" \
    "$python" -u model_ab_conv.py --profile "${model_args[@]}" --output "$lab/profile.json" 2>&1 | tee profile.log
shopt -s nullglob
reports=("$lab"/*.nsys-rep)
test "${#reports[@]}" = 2
for report in "${reports[@]}"; do
    nsys export --type=sqlite --output="${report%.nsys-rep}.sqlite" "$report"
done
sha256sum "$lab"/*.{nsys-rep,sqlite} > trace.sha256
echo CONV_PACK_RUN_COMPLETE
