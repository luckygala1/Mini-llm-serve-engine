"""CUDA Graph compare two GDN a/b projections with one stacked Warp Reduce."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256


def run(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    gemv = extension("gemv_warp_reduce")
    rng = torch.Generator(device="cuda").manual_seed(2708)
    weights = []
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as data:
        for layer in (0, 5, 12, 20, 28, 36, 44, 52, 60):
            combined = []
            for tensor in ("weight_packed", "weight_scale"):
                keys = [next(k for k in data.keys() if k.endswith(
                    f".layers.{layer}.linear_attn.in_proj_{role}.{tensor}")) for role in ("b", "a")]
                combined.append(torch.cat([data.get_tensor(k) for k in keys]).cuda())
            q, s = combined
            weights.append((q.view(torch.uint8), s, (-8*s.float()).bfloat16()))
    x = torch.randn(5120,device="cuda",dtype=torch.bfloat16,generator=rng)

    def separate(pack):
        q, s, m = pack
        b = gemv(q[:48], s[:48], m[:48], x, 128).bfloat16()
        a = gemv(q[48:], s[48:], m[48:], x, 128).bfloat16()
        return b, a

    def stacked(pack):
        return gemv(*pack, x, 128).bfloat16().split(48)

    for w in weights:
        for a,b in zip(separate(w),stacked(w),strict=True):
            assert torch.isfinite(a).all() and torch.equal(a,b)

    graph_pack = []
    for candidate in (separate,stacked):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(8):
                for pack in weights:
                    out = candidate(pack)
        graph_pack.append((graph,out))
    x.neg_()
    expected = separate(weights[-1])
    for graph,out in graph_pack:
        graph.replay()
        assert all(torch.equal(a,b) for a,b in zip(out,expected,strict=True))
    times = [[],[]]
    for pair in range(12):
        for arm in ((0,1) if pair%2==0 else (1,0)):
            graph = graph_pack[arm][0]
            start,stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(30):
                graph.replay()
            stop.record()
            stop.synchronize()
            times[arm].append(start.elapsed_time(stop)*1000/(30*8*len(weights)))
    drops = [100*(1-b/a) for a,b in zip(*times)]
    args.output.write_text(json.dumps(dict(model_sha256=MODEL_SHA,gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),complete=True,bitwise_equal=True,graph_changed_input=True,
        shape=[48,5120],weight_copies=len(weights),times_us=times,base_us=median(times[0]),
        candidate_us=median(times[1]),paired_drop_pct=median(drops),wins=sum(d>0 for d in drops)),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        run(args)
