#!/usr/bin/env bash
# Launch the archived GDN QKV/Z experiment in an isolated source snapshot.
set -euo pipefail

if [[ $# -ne 5 ]]; then
    printf 'Usage: %s PYTHON EXTENSION_DIR MODEL_DIR PROMPT_ARTIFACT NEW_RUN_DIR\n' "$0" >&2
    exit 2
fi
runner_python=$1
installed_ops=$2
model_dir=$3
prompt=$4
run_dir=$5
experiment=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$experiment" rev-parse --show-toplevel)
tested_base=894268c08f42b99997373d7592bb123c153bf781

[[ -x "$runner_python" && -d "$installed_ops" && -f "$model_dir/model.safetensors" && -f "$prompt" ]]
runner_python=$(cd "$(dirname "$runner_python")" && pwd -P)/$(basename "$runner_python")
installed_ops=$(cd "$installed_ops" && pwd -P)
model_dir=$(cd "$model_dir" && pwd -P)
prompt=$(cd "$(dirname "$prompt")" && pwd -P)/$(basename "$prompt")
git -C "$repo" cat-file -e "$tested_base^{commit}"

command -v nvidia-smi >/dev/null
gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$gpu_jobs" ]]; then
    printf 'GPU compute processes active:\n%s\n' "$gpu_jobs" >&2
    exit 1
fi

mkdir -- "$run_dir"
run_dir=$(cd "$run_dir" && pwd -P)
git -C "$repo" archive "$tested_base" src benchmark/external_engines \
    results/shared_w4/20261128_raw_decode_baseline | tar -x -C "$run_dir"
cp -- "$experiment/run.py" "$run_dir/run.py"
(
    cd "$run_dir"
    patch -p1 < "$experiment/candidate.patch"
    shopt -s nullglob
    extensions=("$installed_ops"/_int4*.so)
    if [[ ${#extensions[@]} -eq 0 ]]; then
        printf 'No CUDA extension binaries in %s\n' "$installed_ops" >&2
        exit 1
    fi
    ln -s -- "${extensions[@]}" src/mini_llm/ops/
    export PYTHONPATH="$PWD/src:$PWD/benchmark/external_engines:$PWD/results/shared_w4/20261128_raw_decode_baseline"
    export PYTHONDONTWRITEBYTECODE=1
    {
        printf 'Base Git revision %s\n' "$tested_base"
        nvidia-smi
        sha256sum src/mini_llm/models/qwen3_5/model.py run.py "${extensions[@]}"
        "$runner_python" - <<'PY'
import sys
import torch

from mini_llm.ops.int4_linear import extension

assert torch.cuda.is_available()
assert torch.cuda.get_device_capability() == (12, 0)
assert "RTX 5090" in torch.cuda.get_device_name()
print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
for kind in ("gemv_group128_gdn_lane_pair", "gemv_warp_reduce", "ordered_gdn_ab", "bn32"):
    extension(kind)
PY
    } 2>&1 | tee environment.log
    "$runner_python" -u run.py --model "$model_dir" --prompt-artifact "$prompt" \
        --baseline results/shared_w4/20261128_raw_decode_baseline/mini.json --output report.json \
        2>&1 | tee run.log
)
