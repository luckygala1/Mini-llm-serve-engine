#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 5 || "$#" -gt 6 || ( "$#" -eq 6 && "$6" != --resume-after-mini ) ]]; then
    echo "Usage: bash run_gpu.sh INTEGRATED_K8_DIRECTORY MODEL_DIRECTORY MINI_PYTHON SGLANG_PYTHON OUTPUT_DIR [--resume-after-mini]" >&2
    exit 2
fi

base="$(realpath "$1")"
model="$(realpath "$2")"
# Keep the interpreter symlink inside each venv.
mini_python="$(realpath -s "$3")"
sglang_python="$(realpath -s "$4")"
out="$(realpath -m "$5")"
lab="$(cd "$(dirname "$0")" && pwd)"
shared="$(dirname "$lab")"
baseline="$base/gpu_run/mini.json"
prompt="$base/gpu_run/fixed_prompt.pt"
if [[ ! -r "$baseline" || ! -r "$prompt" || ! -x "$mini_python" || ! -x "$sglang_python" ]]; then
    echo "Missing baseline, fixed prompt, or Python environment" >&2
    exit 2
fi
resume=${6:-}
if [ -z "$resume" ]; then
    mkdir "$out"
else
    test -s "$out/mini.nsys-rep"
    test -s "$out/mini.json"
    test ! -e "$out/sglang.json"
    if [[ -e "$out/sglang.log" || -e "$out/sglang.nsys-rep" ]]; then
        failure_dir="$(mktemp -d "$out/sglang-failure.XXXXXX")"
        for artifact in sglang.log sglang.nsys-rep source.resume.sha256; do
            if [ -e "$out/$artifact" ]; then
                mv "$out/$artifact" "$failure_dir/"
            fi
        done
        printf 'Previous SGLang attempt saved in %s\n' "$failure_dir"
    fi
fi
nsys --version > "$out/nsys-version.txt"
grep -q 'NVIDIA Nsight Systems' "$out/nsys-version.txt"
(cd "$base" && sha256sum -c "$base/gpu_run/binaries.sha256") > "$out/mini-binaries.log"
sha256sum "$lab/"{run_gpu.sh,profile_sglang.py,verify_trace.py} \
    "$shared/20261129_decode_same_batch/"{run_sglang.py,sglang_pad.py} \
    "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" > "$out/source${resume:+.resume}.sha256"

gpu_idle() {
    local processes
    processes="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    if [ -n "$processes" ]; then
        printf 'GPU OCCUPIED\n%s\n' "$processes" >&2
        return 2
    fi
    nvidia-smi >> "$out/nvidia-smi.log"
}

nsys_opts=(profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node
           --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none)
shared_args=(--model "$model" --prompt-artifact "$prompt")

if [ -z "$resume" ]; then
    gpu_idle
    PYTHONPATH="$base/src:$base/benchmark/external_engines:$shared/20261129_decode_same_batch" \
        nsys "${nsys_opts[@]}" --output="$out/mini" "$mini_python" -u \
        "$shared/20261129_decode_paged_k8_integrated/raw_decode.py" mini "${shared_args[@]}" \
        --history "$baseline" --profile --profile-case repeat128 --packed-lm-head --gdn-lane-pack \
        --fuse-gdn-ab-gates --output "$out/mini.json" 2>&1 | tee "$out/mini.log"
fi

gpu_idle
SGLANG_PROFILE_V2=0 PYTHONPATH="$shared/20261129_decode_paged_k8_integrated:$shared/20261129_decode_same_batch" \
    nsys "${nsys_opts[@]}" --trace-fork-before-exec=true --output="$out/sglang" "$sglang_python" -u \
    "$lab/profile_sglang.py" "${shared_args[@]}" --mini "$baseline" --output "$out/sglang.json" \
    2>&1 | tee "$out/sglang.log"

for engine in mini sglang; do
    nsys export --type=sqlite --output="$out/$engine.sqlite" "$out/$engine.nsys-rep" \
        2>&1 | tee "$out/$engine-export.log"
done
"$mini_python" "$lab/verify_trace.py" --baseline "$baseline" --run "$out" --shared "$shared" > "$out/comparison.json"
sha256sum "$out/"{mini,sglang}.{nsys-rep,sqlite} > "$out/trace.sha256"
printf 'SHORT_DECODE_NODE_COMPARISON_COMPLETE\n'
