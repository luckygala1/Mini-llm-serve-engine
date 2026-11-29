#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    printf 'Usage: bash run_integrated.sh BASELINE_DIR K8_DIR PILOT_DIR MODEL_DIR\n' >&2
    exit 2
fi
base="$(realpath "$1")"
k8="$(realpath "$2")"
pilot="$(realpath "$3")"
model="$(realpath "$4")"
trial="$(cd "$(dirname "$0")" && pwd)"
repo="$(realpath "$trial/../../..")"
cd "$repo"
shared="$repo/results/shared_w4"
out="$repo/gpu_run"
mkdir "$out"
python=/workspace/venvs/qwen38-quant/bin/python
prompt="$k8/gpu_run/fixed_prompt.pt"
corpus=/workspace/reference/token-rush/data/quality/chunks.npz
export PYTHONPATH="$repo/src:$repo/benchmark/external_engines:$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch"
export TRITON_CACHE_DIR="$repo/triton-cache"

gpu_idle() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$apps" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$apps" >&2
        return 2
    fi
    nvidia-smi >> "$out/environment.log"
}

test "$(cat "$pilot/exit-status")" = 0
pilot_trial="$pilot/results/shared_w4/20261129_decode_attention_exact_norm"
"$python" - "$pilot_trial/model.json" <<'PY_GATE'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
assert report["complete"] and report["selected_mode"] == "ordered"
cases = report["trials"]["ordered"]
assert set(cases) == {"repeat128", "wiki2048"}
for case in cases.values():
    assert case["numeric_gate"] and case["wins"] >= 5 and case["paired_drop_pct"] > 0
PY_GATE

gpu_idle
(cd "$k8" && sha256sum -c "$k8/gpu_run/binaries.sha256") > "$out/binaries.log"
sha256sum src/mini_llm/{models/qwen3_5/model.py,ops/attention_decode_prepare.py} \
    benchmark/external_engines/run_shared_mini.py \
    "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" > "$out/source.sha256"
"$python" -m pytest -q tests/integration_m1m2/{test_decode_graph,test_engine,test_graph_paged_attention}.py \
    2>&1 | tee "$out/tests.log"
grep -Eq '^28 passed in ' "$out/tests.log"
echo QK_STATS_INTEGRATED_TESTS_COMPLETE

gpu_idle
"$python" -u - "$pilot_trial" "$out/probe.json" <<'PY_PROBE' 2>&1 | tee "$out/probe.log"
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
import probe
from mini_llm.ops.attention_decode_prepare import prepare

pilot_prepare = probe.prepare


def dispatch(*args, mode, save_stats=False):
    if mode == "ordered" and not save_stats:
        return prepare(*args, ordered_stats=True)
    return pilot_prepare(*args, mode=mode, save_stats=save_stats)


probe.prepare = dispatch
path = Path(sys.argv[2])
probe.run(path)
result = json.loads(path.read_text())
assert "ordered" in result["eligible"]
PY_PROBE
echo QK_STATS_INTEGRATED_OPERATOR_COMPLETE

gpu_idle
args=(--model "$model" --prompt-artifact "$prompt")
"$python" -u benchmark/external_engines/run_shared_mini.py "${args[@]}" --corpus "$corpus" \
    --output "$out/cli.json" --gemm-backend ordered_prefill_gdn_ab --reuse-decode-graph --symmetric-vec4 \
    --stack-gdn-ab --fused-kv-gather --rowpair-gate-up --paired-down --paired-gate-up --compact-kv \
    --paged-attention-k8 --varlen-kv --gdn-lane-pack --packed-lm-head --stack-gdn-qkv-z \
    --stack-attention-qkv --fuse-gdn-ab-gates --gdn-ab-stream --fuse-gdn-conv-pack \
    --fuse-attention-decode-prepare --ordered-attention-stats --fuse-decode-residual-norm 2>&1 | tee "$out/cli.log"
echo QK_STATS_INTEGRATED_CLI_COMPLETE

gpu_idle
"$python" -u "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" mini "${args[@]}" \
    --history "$base/gpu_run/mini.json" --packed-lm-head --gdn-lane-pack --fuse-gdn-ab-gates \
    --gdn-ab-stream --fuse-gdn-conv-pack --fuse-attention-decode-prepare --ordered-attention-stats \
    --fuse-decode-residual-norm --output "$out/mini.json" 2>&1 | tee "$out/mini.log"
echo QK_STATS_INTEGRATED_COMPLETE
