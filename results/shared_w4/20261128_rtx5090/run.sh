#!/bin/bash
set -u
root=/tmp/prefill10job-XYUF/corrected/official
base=/workspace/venvs/ext-compare-lIMQ9Z
model=/workspace/shared-w4-f2e0cac-1t3hpf0o
prompt=/workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt
for engine in mini vllm sglang; do
  echo "BEGIN $engine"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo GPU_BUSY; exit 2; }
  if test "$engine" = mini; then
    PYTHONPATH="$root/prefill40/src" /workspace/venvs/qwen38-quant/bin/python -u "$root/shared_gate40/benchmark/external_engines/run_shared_mini.py" --gemm-backend ordered_prefill_gate_up64 --model "$model" --prompt-artifact "$prompt" --output mini.json >mini.log 2>&1
  else
    "$base/$engine/bin/python" -u "$root/compare_b7a995e/benchmark/external_engines/run_external.py" --engine "$engine" --model "$model" --prompt-artifact "$prompt" --output "$engine.json" >"$engine.log" 2>&1
  fi
  echo "END $engine status=$?"
done
python3 "$root/shared_gate40/benchmark/external_engines/compare_requests.py" . >comparison.tmp && mv comparison.tmp comparison.json
status=$?
echo "BENCH_FINISHED status=$status"
exit "$status"
