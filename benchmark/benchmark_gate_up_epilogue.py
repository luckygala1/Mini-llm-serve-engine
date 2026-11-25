"""Isolate decode MLP casts, SiLU and multiply at the 27B intermediate width."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gate_up_epilogue(G, U, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + offsets, offsets < N, other=0.).to(tl.bfloat16).to(tl.float32)
    u = tl.load(U + offsets, offsets < N, other=0.).to(tl.bfloat16).to(tl.float32)
    activated = tl.div_rn(g, 1. + tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offsets, activated * u, offsets < N)


def fused(g, u):
    out = torch.empty_like(g, dtype=torch.bfloat16)
    _gate_up_epilogue[(triton.cdiv(g.numel(), 256),)](g, u, out, g.numel(), 256)
    return out


def eager(g, u):
    return F.silu(g.bfloat16()) * u.bfloat16()


def measure():
    assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader"]).strip()
    gen = torch.Generator(device="cuda").manual_seed(912)
    layers, width, replays = 64, 17408, 32
    g, u = [torch.randn((layers, width), device="cuda", generator=gen) for _ in range(2)]
    graphs, outputs = {}, {}
    for mode, fn in (("eager", eager), ("fused", fused)):
        fn(g[0], u[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[mode] = [fn(g[i], u[i]) for i in range(layers)]
        graphs[mode] = graph

    quality = []
    for scale in (0.01, 1., 10., 32.):
        g.normal_(std=scale, generator=gen)
        u.normal_(std=scale, generator=gen)
        for graph in graphs.values():
            graph.replay()
        a, b = (torch.stack(outputs[mode]) for mode in graphs)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        diff = (a.float() - b.float()).abs()
        quality.append(dict(scale=scale, elements=a.numel(),
                            differing_bits=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                            max_abs=float(diff.max()), mean_abs=float(diff.mean())))
    g.normal_(generator=gen)
    u.normal_(generator=gen)
    trials = []
    for pair in range(10):
        order = list(graphs) if pair % 2 == 0 else list(reversed(graphs))
        times = {}
        for mode in order:
            graph = graphs[mode]
            for _ in range(3):
                graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            times[mode] = start.elapsed_time(end) * 1000 / replays
        trials.append(dict(order=order, us_per_64=times, ratio=times["eager"]/times["fused"]))
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                cuda=torch.version.cuda, commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                width=width, layers=layers, replays=replays, quality=quality, trials=trials,
                median_paired_ratio=statistics.median(t["ratio"] for t in trials))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    with p.parse_args().output.open("x") as out:
        json.dump(measure(), out, indent=2)
