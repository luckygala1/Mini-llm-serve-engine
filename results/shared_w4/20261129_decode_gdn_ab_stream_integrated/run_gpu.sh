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
cd "$repo"
python=/workspace/venvs/qwen38-quant/bin/python
out="$repo/gpu_run"
mkdir "$out"
baseline="$base/gpu_run/mini.json"
prompt="$base/gpu_run/fixed_prompt.pt"
corpus=/workspace/reference/token-rush/data/quality/chunks.npz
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
test -r "$corpus"
(cd "$base" && sha256sum -c "$base/gpu_run/binaries.sha256") > "$out/binaries.log"
for extension in "$base"/src/mini_llm/ops/*.so; do
    ln -s "$extension" "$repo/src/mini_llm/ops/"
done
sha256sum src/mini_llm/{engine/{cuda_graph_runner,hybrid_model_runner}.py,models/qwen3_5/model.py} \
    benchmark/external_engines/run_shared_mini.py tests/integration_m1m2/test_decode_graph.py \
    "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" > "$out/source.sha256"

"$python" -m pytest -q tests/integration_m1m2/{test_decode_graph,test_engine,test_graph_paged_attention}.py \
    2>&1 | tee "$out/tests.log"
grep -Eq '^[0-9]+ passed(, [0-9]+ warnings?)? in ' "$out/tests.log"
printf 'GDN_AB_STREAM_INTEGRATION_TESTS_COMPLETE\n'

gpu_idle
args=(--model "$model" --prompt-artifact "$prompt")
"$python" -u benchmark/external_engines/run_shared_mini.py "${args[@]}" --corpus "$corpus" \
    --output "$out/cli.json" --gemm-backend ordered_prefill_gdn_ab --reuse-decode-graph --symmetric-vec4 \
    --stack-gdn-ab --fused-kv-gather --rowpair-gate-up --paired-down --paired-gate-up --compact-kv \
    --paged-attention-k8 --varlen-kv --gdn-lane-pack --packed-lm-head --stack-gdn-qkv-z \
    --stack-attention-qkv --fuse-gdn-ab-gates --gdn-ab-stream \
    2>&1 | tee "$out/cli.log"
printf 'GDN_AB_STREAM_INTEGRATION_CLI_COMPLETE\n'

gpu_idle
"$python" -u "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" mini "${args[@]}" \
    --history "$baseline" --packed-lm-head --gdn-lane-pack --fuse-gdn-ab-gates --gdn-ab-stream \
    --output "$out/mini.json" 2>&1 | tee "$out/mini.log"
printf 'GDN_AB_STREAM_INTEGRATION_TIMING_COMPLETE\n'

gpu_idle
nsys --version > "$out/nsys-version.txt"
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --sample=none --cpuctxsw=none --output="$out/integrated" \
    "$python" -u "$shared/20261129_decode_gdn_ab_stream/stream_ab.py" "${args[@]}" \
    --baseline "$baseline" --profile --output "$out/profile.json" \
    2>&1 | tee "$out/profile.log"
nsys export --type=sqlite --output="$out/integrated.sqlite" "$out/integrated.nsys-rep" \
    2>&1 | tee "$out/export.log"
"$python" - "$shared" "$out/integrated.sqlite" > "$out/streams.json" <<'PY'
import json
from pathlib import Path
import sys

shared = Path(sys.argv[1])
sys.path[:0] = [str(shared / directory) for directory in
               ("20261129_decode_sglang_nodes", "20261129_decode_gdn_ab_stream")]
from analyze_streams import analyze
from verify_model import verify_streams

result = analyze(Path(sys.argv[2]))
verify_streams(result)
print(json.dumps(result, indent=2, allow_nan=False))
PY
sha256sum "$out/"integrated.{nsys-rep,sqlite} > "$out/trace.sha256"
printf 'GDN_AB_STREAM_INTEGRATION_COMPLETE\n'
