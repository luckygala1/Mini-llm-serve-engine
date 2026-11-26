set -euo pipefail
out=$1
repo=$(ls -dt /workspace/gemv03-* | head -1)
cd "$repo"
source /workspace/venvs/qwen38-quant/bin/activate
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/stacked" python -u -c 'import pathlib,sys; p=pathlib.Path(sys.argv.pop(1)); exec(compile(p.read_text(),str(p),"exec"),dict(__name__="__main__",__file__="benchmark/profiling/decoder_w4_fixed.py"))' "$out/profile.py" "$out/trial.json"
nsys export --type=sqlite --output="$out/stacked.sqlite" "$out/stacked.nsys-rep"
