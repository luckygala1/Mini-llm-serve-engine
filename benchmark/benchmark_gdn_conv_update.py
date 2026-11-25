"""Stateful one-token width-four causal convolution on the 27B GDN shape."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mini_llm.models.qwen3_5.ops import conv_forward


@triton.jit
def _update(X, STATE, W, Y, C: tl.constexpr, BLOCK: tl.constexpr):
    ch = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ch < C
    base = ch * 4
    a = tl.load(STATE + base + 1, valid, other=0.)
    b = tl.load(STATE + base + 2, valid, other=0.)
    c = tl.load(STATE + base + 3, valid, other=0.)
    x = tl.load(X + ch, valid, other=0.)
    acc = a.to(tl.float32) * tl.load(W + base, valid, other=0.).to(tl.float32)
    acc = tl.fma(b.to(tl.float32), tl.load(W + base + 1, valid, other=0.).to(tl.float32), acc)
    acc = tl.fma(c.to(tl.float32), tl.load(W + base + 2, valid, other=0.).to(tl.float32), acc)
    acc = tl.fma(x.to(tl.float32), tl.load(W + base + 3, valid, other=0.).to(tl.float32), acc)
    z = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + ch, tl.div_rn(z, 1. + tl.exp(-z)), valid)
    tl.store(STATE + base, a, valid)
    tl.store(STATE + base + 1, b, valid)
    tl.store(STATE + base + 2, c, valid)
    tl.store(STATE + base + 3, x, valid)


def fused(x, state, w):
    channels = x.shape[1]
    y = torch.empty_like(x)
    _update[(triton.cdiv(channels, 256),)](x, state, w, y, channels, 256)
    return y


def measure():
    assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip()
    layers, channels = 48, 10240
    gen = torch.Generator(device="cuda").manual_seed(684)
    def random(*shape):
        return torch.randn(shape, device="cuda", generator=gen).bfloat16()
    initial = random(layers,1,channels,4)
    weight = random(layers,channels,1,4)
    x = random(layers,1,channels,1)
    graphs, states, outputs = {}, {}, {}
    for mode in ("transformers","fused"):
        st = initial.clone()
        def apply(i):
            if mode == "fused":
                return fused(x[i],st[i],weight[i])
            return conv_forward(x[i],SimpleNamespace(conv=st[i],initialized=True),weight[i],"transformers")
        apply(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ys = [apply(i) for i in range(layers)]
        graphs[mode],states[mode],outputs[mode]=graph,st,ys
        st.copy_(initial)
    expected = initial.clone()
    checks = []
    for _ in range(8):
        x.normal_(generator=gen)
        expected = torch.cat((expected[...,1:],x),-1)
        for mode,graph in graphs.items():
            graph.replay()
            assert torch.equal(states[mode],expected)
        a,b = (torch.stack(ys) for ys in outputs.values())
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        diff=(b.float()-a.float()).abs()
        checks.append(dict(elements=a.numel(),different_bits=int((a.view(torch.int16)!=b.view(torch.int16)).sum()),
                           max_abs=float(diff.max()),rel_l2=float(diff.norm()/a.float().norm()),state_exact=True))
    trials=[]
    for i in range(10):
        order=list(graphs) if i%2==0 else list(reversed(graphs))
        times={}
        for mode in order:
            for _ in range(4):
                graphs[mode].replay()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(32):
                graphs[mode].replay()
            end.record()
            end.synchronize()
            times[mode]=start.elapsed_time(end)*1000/32
        trials.append(dict(order=order,us_per_48=times,ratio=times["transformers"]/times["fused"]))
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),cuda=torch.version.cuda,triton=triton.__version__,seed=684,checks=checks,trials=trials,
                median_ratio=statistics.median(t["ratio"] for t in trials))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    with cli.parse_args().output.open("x") as out:
        json.dump(measure(),out,indent=2)
