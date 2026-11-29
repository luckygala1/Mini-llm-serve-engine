#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ] || [[ ! "$1" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: launch.sh PINNED_EXPERIMENT_SHA" >&2
    exit 2
fi
revision="$1"
repo=/workspace/Mini-llm-serve-engine
runs=/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1
baseline="$runs/residual-norm-integrated-20261129-4494dd8"
k8="$runs/attention-k8-integrated-20261129-6c850f0"
model=/workspace/shared-w4-f2e0cac-1t3hpf0o
out="$runs/attention-exact-norm-20261129-${revision:0:7}"
trial=results/shared_w4/20261129_decode_attention_exact_norm
test "$(hostname)" = cpod-1xyo80prmoti
test "$(git -C "$repo" rev-parse "$revision^{commit}")" = "$revision"
test "$(cat "$baseline/exit-status")" = 0
test -r "$k8/gpu_run/fixed_prompt.pt"
test -r "$model/config.json"
mkdir "$out"
git -C "$repo" archive "$revision" \
    "$trial" src/mini_llm/ops/attention_decode_prepare.py benchmark/external_engines \
    results/shared_w4/20261129_decode_attention_prepare/model_ab_attention.py \
    results/shared_w4/20261129_decode_gdn_ab_stream/stream_ab.py \
    results/shared_w4/20261129_decode_gateup_cta/model_ab.py \
    results/shared_w4/20261129_decode_paged_k8_integrated/raw_decode.py \
    results/shared_w4/20261129_decode_same_batch \
    | tar -xC "$out"
printf '%s\n' "$revision" > "$out/commit.txt"
nohup bash -c '
    set -euo pipefail
    trap "echo \$? > \"$1/exit-status\"" EXIT
    bash "$1/$2/run_gpu.sh" "$3" "$4" "$5"
' bash "$out" "$trial" "$baseline" "$k8" "$model" > "$out/run.log" 2>&1 </dev/null &
printf '%s\n' "$!" > "$out/pid"
printf 'QK_STATS_LAUNCHED %s\n' "$out"
