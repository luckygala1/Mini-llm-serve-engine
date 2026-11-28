"""Shared-W4 down projection: compare CTA width and paired group-round loads."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
from torch.utils.cpp_extension import load

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256


def run(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    assert torch.cuda.get_device_capability() == (12,0)
    source = Path(__file__).with_name("down.cu")
    ext = load(name="int4_symmetric_down_probe", sources=[str(source)], extra_cflags=["-O3"],
               extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"], verbose=True)
    names = ("vec4_w4","vec4_w8","vec4_pairloads")
    ops = dict(zip(names,(ext.int4_gemv_group128_vec4_symmetric,
        ext.int4_gemv_symmetric_vec4_w8, ext.int4_gemv_symmetric_vec4_pairloads),strict=True))
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    stable = extension("gemv_group128_vec4_symmetric")
    n,k = 5120,17408
    original,packed = [],[]
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as weights:
        names_in_file = weights.keys()
        for layer in (0,7,15,23,31,39,47,55,63):
            key, = (s for s in names_in_file if s.endswith(f".layers.{layer}.mlp.down_proj.weight_packed"))
            stem = key.removesuffix(".weight_packed")
            assert tuple(weights.get_tensor(stem+".weight_shape").tolist()) == (n,k)
            q = weights.get_tensor(key).view(torch.uint8).cuda()
            s = weights.get_tensor(stem+".weight_scale").cuda()
            m = (-8*s.float()).bfloat16()
            assert torch.isfinite(s).all() and torch.equal(m.float(),-8*s.float())
            original.append((q,s,m))
            view = q.reshape(n, k//1024, 2, 4, 32, 2)
            paired = view.permute(0,1,3,4,2,5).contiguous().view_as(q)
            assert torch.equal(view,paired.reshape(n,k//1024,4,32,2,2).permute(0,1,4,2,3,5))
            packed.append((paired,s,m))

    buffers = {name: packed if name=="vec4_pairloads" else original for name in names}
    x = torch.randn(k,device="cuda",dtype=torch.bfloat16,generator=rng)

    def check(a,b,name):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        error = (a-b).double()
        result = dict(bitwise_equal=torch.equal(a,b), max_abs=error.abs().max().item(),
            relative_l2=(error.norm()/a.double().norm()).item(),
            bf16_mismatches=(a.bfloat16()!=b.bfloat16()).count_nonzero().item())
        if name!="vec4_w8":
            assert result["bitwise_equal"]
        return result

    correctness = {name: [] for name in names}
    for i,values in enumerate(original):
        ref = stable(*values,x,128)
        for name in names:
            correctness[name].append(check(ref,ops[name](*buffers[name][i],x,128),name))
    graphs, outputs = {},{}
    for name in names:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(2):
                for values in buffers[name]:
                    output = ops[name](*values,x,128)
        graphs[name],outputs[name] = graph,output
    x.copy_(-x.roll(113))
    ref = stable(*original[-1],x,128)
    replay = {}
    for name in names:
        graphs[name].replay()
        replay[name] = check(ref,outputs[name],name)
        for _ in range(8):
            graphs[name].replay()
    torch.cuda.synchronize()

    times = {name:[] for name in names}
    for order in list(permutations(names))*2:
        for name in order:
            begin,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(10):
                graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(begin.elapsed_time(end)*1000/(20*len(original)))
    reductions = {name:[100*(1-v/b) for b,v in zip(times["vec4_w4"],t,strict=True)]
                  for name,t in times.items()}
    report = dict(complete=True,model_sha256=MODEL_SHA,gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),shape=(n,k),source_sha256=sha256(source),
        extension_sha256=sha256(Path(ext.__file__)),correctness=correctness,changed_input=replay,
        samples_us=times,median_us={n:median(t) for n,t in times.items()}, paired_drops_pct=reductions,
        median_paired_drop_pct={n:median(t) for n,t in reductions.items()},
        wins={n:sum(v>0 for v in t) for n,t in reductions.items()})
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with torch.inference_mode():
        assert not args.output.exists()
        run(args)
