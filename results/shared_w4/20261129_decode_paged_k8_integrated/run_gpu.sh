#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || { [ "$#" -eq 3 ] && [ "$3" != --resume-after-tests ]; }; then
    echo "Usage: bash run_gpu.sh BASELINE_GPU_DIRECTORY MODEL_DIRECTORY [--resume-after-tests]" >&2
    exit 2
fi

baseline="$(realpath "$1")"
model_dir="$(realpath "$2")"
lab="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$lab/../../.." && pwd)"
same_batch="$repo/results/shared_w4/20261129_decode_same_batch"
mini_python=/workspace/venvs/qwen38-quant/bin/python
external_env=/workspace/venvs/ext-compare-lIMQ9Z
corpus=/workspace/reference/token-rush/data/quality/chunks.npz
run_dir="$repo/gpu_run"
resume=${3:-}
if [ -z "$resume" ]; then
    mkdir "$run_dir"
fi
cd "$repo"
export PYTHONPATH="$repo/src:$repo/benchmark/external_engines:$run_dir:$same_batch"
export TORCH_CUDA_ARCH_LIST=12.0
base_args=(--model "$model_dir" --prompt-artifact "$run_dir/fixed_prompt.pt")
console_logs="$run_dir"

gpu_idle() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$apps" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$apps"
        return 2
    fi
}

gpu_idle
test -x "$mini_python"
test -r "$baseline/mini.json"
if [ -z "$resume" ]; then
    {
        nvidia-smi
        nvcc --version
        "$mini_python" -c 'import sys, torch; assert torch.cuda.get_device_capability() == (12, 0); print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
    } | tee "$console_logs/environment.log"
    sha256sum csrc/optimized/paged_attention_k8.cu setup_int4.py \
        src/mini_llm/attention/{paged_k8.py,fused_gather.py} \
        benchmark/external_engines/run_shared_mini.py \
        tests/integration_m1m2/test_fused_gather_varlen_kv.py > "$run_dir/source.sha256"
    for library in "$baseline"/src/mini_llm/ops/*.so; do
        test -f "$library"
        ln -s "$library" src/mini_llm/ops/
    done
    MAX_JOBS=2 "$mini_python" setup_int4.py --paged-k8-only build_ext --inplace 2>&1 | tee "$console_logs/build.log"
    "$mini_python" -c 'import torch; from mini_llm.ops import _paged_attention_k8 as op; assert callable(op.launch_qk) and callable(op.launch_pv); print(op.__file__)' \
        | tee "$console_logs/extension.log"
    sha256sum src/mini_llm/ops/*.so > "$run_dir/binaries.sha256"
    "$mini_python" -m pytest -rv \
        tests/integration_m1m2/test_fused_gather_compact_kv.py \
        tests/integration_m1m2/test_fused_gather_varlen_kv.py \
        tests/integration_m1m2/test_graph_paged_attention.py 2>&1 | tee "$console_logs/tests.log"
else
    test ! -e "$run_dir/cli.json"
    sha256sum -c "$run_dir/source.sha256"
    sha256sum -c "$run_dir/binaries.sha256"
fi
grep -Eq '^=+ 16 passed in ' "$console_logs/tests.log"
printf 'PAGED_K8_EXTENSION_VALIDATED\n'

test -r "$corpus"
"$mini_python" - "$baseline/mini.json" "$run_dir/fixed_prompt.pt" "$corpus" <<'PY'
import json
from pathlib import Path
import sys
import torch

from workload import sha256

baseline = json.loads(Path(sys.argv[1]).read_text())
prompt = baseline["prompts"]["repeat128"]
assert baseline["complete"] and prompt[:16] * 8 == prompt
assert sha256(Path(sys.argv[3])) == baseline["corpus_sha256"]
torch.save({"input_ids": torch.tensor([prompt[:16]], dtype=torch.long)}, sys.argv[2])
PY

gpu_idle
"$mini_python" -u benchmark/external_engines/run_shared_mini.py "${base_args[@]}" \
    --corpus "$corpus" --output "$run_dir/cli.json" --gemm-backend ordered_prefill_gdn_ab \
    --reuse-decode-graph --symmetric-vec4 --stack-gdn-ab --fused-kv-gather --rowpair-gate-up \
    --paired-down --paired-gate-up --compact-kv --paged-attention-k8 --varlen-kv --gdn-lane-pack \
    --packed-lm-head --stack-gdn-qkv-z --stack-attention-qkv --fuse-gdn-ab-gates \
    2>&1 | tee "$console_logs/cli.log"
"$mini_python" - "$run_dir/cli.json" "$baseline/mini.json" <<'PY'
import json
from pathlib import Path
import sys

cli, baseline = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
assert cli["paged_k8_decode"] and not cli["split_value_decode"]
assert cli["prompt_ids"] == baseline["prompts"]["wiki2048"]
expected = baseline["cases"]["wiki2048"]["trials"][0]["token_ids"][:20]
assert len(cli["trials"]) == 6 and all(trial["token_ids"] == expected for trial in cli["trials"])
assert cli["graph_seed"]["token_ids"] == expected
PY
printf 'PAGED_K8_CLI_VALIDATED\n'

"$mini_python" - "$same_batch/raw_decode.py" "$run_dir/raw_decode.py" <<'PY'
from pathlib import Path
import sys

src, out = map(Path, sys.argv[1:])
text = src.read_text()
old = "compact_kv=True, varlen_kv=True, split_attention_v=True))"
new = "compact_kv=True, varlen_kv=True, paged_k8=True))"
assert text.count(old) == 1
text = text.replace(old, new)
tag = "report.update(head=head_report,"
assert text.count(tag) == 1
text = text.replace(tag, "report.update(attention='paged_k8_sm120', head=head_report,")
flag = "fused_kv_gather=True, split_attention_v=True"
assert text.count(flag) == 1
text = text.replace(flag, "fused_kv_gather=True, split_attention_v=False, paged_k8=True")
out.write_text(text)
PY
sha256sum "$run_dir/raw_decode.py" >> "$run_dir/source.sha256"
gpu_idle
steady_args=(--history "$baseline/mini.json")
mini_opts=(--packed-lm-head --gdn-lane-pack --fuse-gdn-ab-gates)
"$mini_python" -u "$run_dir/raw_decode.py" mini "${base_args[@]}" "${steady_args[@]}" \
    "${mini_opts[@]}" --output "$run_dir/mini.json" 2>&1 | tee "$console_logs/mini.log"
"$mini_python" - "$run_dir/mini.json" "$baseline/mini.json" <<'PY'
import json
from pathlib import Path
import sys

mini, baseline = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
assert mini["complete"] and mini["attention"] == "paged_k8_sm120"
assert mini["prompts"] == baseline["prompts"] and mini["timed_output_boundary"] == [33, 240]
for name, case in mini["cases"].items():
    expected = baseline["cases"][name]["trials"][0]["token_ids"]
    assert len(case["trials"]) == 3 and all(t["token_ids"] == expected for t in case["trials"])
PY
printf 'PAGED_K8_STEADY_VALIDATED\n'

gpu_idle
nsys --version > "$console_logs/nsys-version.txt"
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none \
    --output="$run_dir/decode" "$mini_python" -u "$run_dir/raw_decode.py" mini \
    "${base_args[@]}" "${steady_args[@]}" "${mini_opts[@]}" \
    --profile --output "$run_dir/profile.json" 2>&1 | tee "$console_logs/profile.log"
nsys export --type=sqlite --output="$run_dir/decode.sqlite" "$run_dir/decode.nsys-rep" \
    2>&1 | tee "$console_logs/nsys-export.log"
sha256sum "$run_dir/decode.nsys-rep" "$run_dir/decode.sqlite" > "$run_dir/trace.sha256"
printf 'PAGED_K8_PROFILE_CAPTURED\n'

vllm_python="$external_env/vllm/bin/python"
sglang_python="$external_env/sglang/bin/python"
if [ -x "$vllm_python" ]; then
    gpu_idle
    VLLM_WORKER_MULTIPROC_METHOD=spawn "$vllm_python" -u "$run_dir/raw_decode.py" vllm \
        "${base_args[@]}" "${steady_args[@]}" --output "$run_dir/vllm.json" \
        2>&1 | tee "$console_logs/vllm.log"
    printf 'PAGED_K8_VLLM_COMPLETE\n'
else
    printf 'vLLM environment missing at %s\n' "$vllm_python" >> "$run_dir/external_status.txt"
fi
if [ -x "$sglang_python" ]; then
    gpu_idle
    "$sglang_python" -u "$same_batch/run_sglang.py" "${base_args[@]}" --mini "$run_dir/mini.json" \
        --output "$run_dir/sglang.json" 2>&1 | tee "$console_logs/sglang.log"
    printf 'PAGED_K8_SGLANG_COMPLETE\n'
else
    printf 'SGLang environment missing at %s\n' "$sglang_python" >> "$run_dir/external_status.txt"
fi
if [ -r "$run_dir/vllm.json" ] && [ -r "$run_dir/sglang.json" ]; then
    "$mini_python" "$same_batch/compare_decode.py" "$run_dir/mini.json" "$run_dir/vllm.json" \
        "$run_dir/sglang.json" > "$run_dir/comparison.json"
    printf 'PAGED_K8_THREE_ENGINES_COMPLETE\n'
fi
printf 'PAGED_K8_INTEGRATION_COMPLETE\n'
