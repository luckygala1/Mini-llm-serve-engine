#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash run_gpu.sh INTEGRATED_K8_DIRECTORY MODEL_DIRECTORY" >&2
    exit 2
fi

base="$(realpath "$1")"
model="$(realpath "$2")"
lab="$(cd "$(dirname "$0")" && pwd)"
shared="$(dirname "$lab")"
repo="$(cd "$lab/../../.." && pwd)"
python=/workspace/venvs/qwen38-quant/bin/python
out="$repo/gpu_run"
baseline="$base/gpu_run/mini.json"
prompt="$base/gpu_run/fixed_prompt.pt"
mkdir "$out"
export PYTHONPATH="$repo/src:$repo/benchmark/external_engines:$shared/20261129_decode_gateup_cta:$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch"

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
test -r "$baseline"
test -r "$prompt"
(cd "$base" && sha256sum -c "$base/gpu_run/binaries.sha256") > "$out/base-binaries.log"
for extension in "$base"/src/mini_llm/ops/*.so; do
    ln -s "$extension" "$repo/src/mini_llm/ops/"
done
sha256sum "$repo"/src/mini_llm/ops/*.so > "$out/binaries.sha256"
sha256sum "$repo/src/mini_llm/models/qwen3_5/model.py" "$lab/"{run_gpu.sh,stream_ab.py} \
          "$shared/20261129_decode_gateup_cta/model_ab.py" > "$out/source.sha256"

args=(--model "$model" --prompt-artifact "$prompt" --baseline "$baseline")
"$python" -u "$lab/stream_ab.py" "${args[@]}" --output "$out/model_ab.json" 2>&1 | tee "$out/model_ab.log"
"$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["complete"]; sys.exit(0 if d["numeric_gate_passed"] else 3)' "$out/model_ab.json"
printf 'GDN_AB_STREAM_TIMING_COMPLETE\n'

gpu_idle
nsys --version > "$out/nsys-version.txt"
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --sample=none --cpuctxsw=none --output="$out/candidate" \
    "$python" -u "$lab/stream_ab.py" "${args[@]}" --profile --output "$out/profile.json" \
    2>&1 | tee "$out/profile.log"
nsys export --type=sqlite --output="$out/candidate.sqlite" "$out/candidate.nsys-rep" \
    2>&1 | tee "$out/export.log"
"$python" "$shared/20261128_raw_decode_baseline/analyze_nodes.py" "$out/candidate.sqlite" > "$out/nodes.json"
"$python" - "$shared/20261129_decode_sglang_nodes" "$out/candidate.sqlite" > "$out/streams.json" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from analyze_streams import analyze

result = analyze(Path(sys.argv[2]))
assert len(result["streams"]) == 2
auxiliary = {row["symbol"]: row["total_calls"] for row in result["streams"][1]["kernels"]}
assert auxiliary == {"int4_gemv_warp_reduce_kernel": 48 * 32, "_gdn_ab_gates": 48 * 32}, auxiliary
print(json.dumps(result, indent=2, allow_nan=False))
PY
sha256sum "$out/"candidate.{nsys-rep,sqlite} > "$out/trace.sha256"
printf 'GDN_AB_STREAM_EXPERIMENT_COMPLETE\n'
