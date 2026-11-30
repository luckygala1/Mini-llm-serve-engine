#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    printf 'Usage: bash cli_smoke.sh OUTPUT MODEL FIXED_PROMPT\n' >&2
    exit 2
fi
out="$(realpath -m "$1")"
model="$(realpath "$2")"
prompt="$(realpath "$3")"
cd "$(dirname "$0")/../.."
python=/workspace/venvs/qwen38-quant/bin/python
export PYTHONPATH="$PWD/src:$PWD/benchmark/external_engines:$PWD/results/shared_w4/20261129_decode_same_batch"
export TRITON_CACHE_DIR="$(dirname "$out")/triton-cache"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$python" -u benchmark/external_engines/run_shared_mini.py \
    --model "$model" --prompt-artifact "$prompt" --output "$out" \
    --gemm-backend ordered_prefill_gdn_ab --reuse-decode-graph --symmetric-vec4 \
    --stack-gdn-ab --fused-kv-gather --rowpair-gate-up --paired-down --paired-gate-up \
    --compact-kv --varlen-kv --paged-attention-k8 --gdn-lane-pack --packed-lm-head \
    --stack-gdn-qkv-z --stack-attention-qkv --fuse-gdn-ab-gates --gdn-ab-stream --fuse-gdn-conv-pack \
    --fuse-attention-decode-prepare --ordered-attention-stats --fuse-decode-residual-norm \
    --fuse-decode-kv-write --fuse-paged-k8-gate --inplace-gdn-state --tensor-core-prefill mlp-gdn-upper-half
