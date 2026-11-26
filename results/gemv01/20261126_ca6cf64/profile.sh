set -eo pipefail
old=/workspace/mini-convengine-012fc8b
out=/tmp/gemv01-status
if test -e "$out/trial.json"; then exit 2; fi
git -C "$old" fetch /tmp/gemv01-baseline.bundle HEAD
repo=$(mktemp -d /workspace/gemv01-fixed-XXXX)
git -C "$old" worktree add --detach "$repo" ca6cf6465f2dec2dc77c34ec4ca4d5155fce3865
cd "$repo"
ln -s "$old"/src/mini_llm/ops/*.so src/mini_llm/ops/
source /workspace/venvs/qwen38-quant/bin/activate
nvidia-smi
ls -l src/mini_llm/ops/*.so
python - <<'PY'
from pathlib import Path
p=Path('benchmark/profiling/decoder_w4_fixed.py')
s=p.read_text().replace("gemv_backend='decoder_w4'", "gemv_backend='decoder_mlp_head_vec4'")
s=s.replace("    runner.check_finite=False", """    from mini_llm.models.qwen3_5.model import GatedDeltaNet
    convs=[m for m in runner.model.modules() if isinstance(m,GatedDeltaNet)]
    assert len(convs)==48
    for m in convs:
        m.fuse_decode_conv=True
    runner.check_finite=False""")
Path('/tmp/gemv01-status/fixed.py').write_text(s)
compile(s,str(p),'exec')
PY
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/profile" python -u -c 'import pathlib; p=pathlib.Path("/tmp/gemv01-status/fixed.py"); exec(compile(p.read_text(),str(p),"exec"),dict(__name__="__main__",__file__="benchmark/profiling/decoder_w4_fixed.py"))' "$out/trial.json"
nsys export --type=sqlite --output="$out/profile.sqlite" "$out/profile.nsys-rep"
gzip -c "$out/profile.sqlite" > "$out/profile.sqlite.gz"
echo EXPORTED
