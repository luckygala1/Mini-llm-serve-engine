"""Measure the cost of single-layout index calculation on real gate/up weights."""
import argparse
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch

from mini_llm.ops.int4_linear import Int4Linear
from workload import MODEL_SHA, sha256


def evaluate(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    n,k = 17408,5120
    opts = dict(gemv_backend="decoder_mlp_head_vec4",gemm_backend="ordered_gate_up_tiled",symmetric_vec4=True)
    layers = []
    with safe_open(str(args.checkpoint),framework="pt",device="cpu") as data:
        for layer in (0,16,32,48):
            key, = (s for s in data.keys() if s.endswith(f".layers.{layer}.mlp.gate_proj.weight_packed"))
            stem = key.removesuffix(".weight_packed")
            q = data.get_tensor(key).view(torch.uint8).cuda()
            s = data.get_tensor(stem+".weight_scale").cuda()
            m = (-8*s.float()).bfloat16()
            a = Int4Linear(q,s,m,(n,k),**opts)
            b = Int4Linear(q,s,m,(n,k),paired_gate_up=True,**opts)
            layers.append((a,b))
    x = torch.randn((129,k),device="cuda",dtype=torch.bfloat16,generator=rng)
    result = {}
    for rows in (2,16,48,49,96,97,128,129):
        graphs = []
        cut = x[:rows]
        for a,b in layers:
            ref = a(cut)
            assert torch.isfinite(ref).all() and torch.equal(ref,b(cut))
        for arm in (0,1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for pair in layers:
                    pair[arm](cut)
            graphs.append(graph)
        times = [],[]
        for pair in range(8):
            for arm in ((0,1) if pair%2==0 else (1,0)):
                a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(8):
                    graphs[arm].replay()
                b.record()
                b.synchronize()
                times[arm].append(a.elapsed_time(b)*1000/32)
        drops = [100*(1-b/a) for a,b in zip(*times)]
        result[rows] = dict(base_us=median(times[0]),candidate_us=median(times[1]),
                            median_paired_drop_pct=median(drops),samples_us=times,bitwise_equal=True)
    args.output.write_text(json.dumps(dict(model_sha256=MODEL_SHA,cases=result),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with torch.inference_mode():
        assert not args.output.exists()
        evaluate(args)
