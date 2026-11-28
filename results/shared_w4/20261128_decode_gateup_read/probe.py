"""Test coalescing two row loads into one uint32 for real Shared-W4 gate/up weights."""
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
    source = Path(__file__).with_name("gateup.cu")
    ext = load(name="int4_gateup_read_probe", sources=[str(source)], extra_cflags=["-O3"],
               extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"], verbose=True)
    names = ("rowpair", "adjacent32", "gate_up32")
    ops = dict(zip(names,(ext.int4_gemv_symmetric_rowpair, ext.int4_gemv_adjacent32,
                          ext.int4_gemv_gate_up32),strict=True))
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    stable = extension("gemv_group128_vec4_symmetric_rowpair")
    n,k = 34816,5120
    buffers = {name: [] for name in names}
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as weights:
        names_in_file = weights.keys()
        for layer in (0,7,15,23,31,39,47,55,63):
            stems = [next(s for s in names_in_file if s.endswith(
                f".layers.{layer}.mlp.{role}.weight_packed")).removesuffix(".weight_packed")
                for role in ("gate_proj", "up_proj")]
            q = torch.cat([weights.get_tensor(stem+".weight_packed") for stem in stems]).view(torch.uint8).cuda()
            scale = torch.cat([weights.get_tensor(stem+".weight_scale") for stem in stems]).cuda()
            minimum = (-8*scale.float()).bfloat16()
            assert q.shape == (n,k//2) and torch.isfinite(scale).all()
            buffers["rowpair"].append((q,scale,minimum))
            adjacent = q.view(n//2,2,k//4,2).permute(0,2,1,3).contiguous()
            matching = q.view(2,n//2,k//4,2).permute(1,2,0,3).contiguous()
            assert torch.equal(adjacent.permute(0,2,1,3).reshape_as(q),q)
            assert torch.equal(matching.permute(2,0,1,3).reshape_as(q),q)
            buffers["adjacent32"].append((adjacent.view_as(q),scale,minimum))
            buffers["gate_up32"].append((matching.view_as(q),scale,minimum))

    original = buffers["rowpair"]
    x = torch.randn(k,device="cuda",dtype=torch.bfloat16,generator=rng)

    def check(a,b,name):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        error = (a-b).double()
        result = dict(bitwise_equal=torch.equal(a,b), max_abs=error.abs().max().item(),
            relative_l2=(error.norm()/a.double().norm()).item(),
            bf16_mismatches=(a.bfloat16()!=b.bfloat16()).count_nonzero().item())
        assert result["bitwise_equal"], (name,result)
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
    reductions = {name:[100*(1-v/b) for b,v in zip(times["rowpair"],t,strict=True)]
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
