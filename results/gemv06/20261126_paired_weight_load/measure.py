"""Compare two symbols from a single build on rotating 34816 x 5120 weights."""
import json
import statistics
import sys
from pathlib import Path

import torch
from mini_llm.ops import _int4_gemv_group128 as ext

ops = [ext.int4_gemv_group128_vec4, ext.int4_gemv_vec4_paired_load]
torch.manual_seed(2706)
device = 'cuda'
rows, k = 34816, 5120
weights = [(torch.randint(256, (rows, k//2), dtype=torch.uint8, device=device),
            torch.rand(rows, k//128, dtype=torch.bfloat16, device=device),
            torch.randn(rows, k//128, dtype=torch.bfloat16, device=device)) for _ in range(9)]
# Baseline bytes: [row, round_pair, half, warp, lane, byte].
def pack_pairs(weight):
    tiled = weight.reshape(rows, k // 1024, 2, 4, 32, 2)
    return tiled.permute(0, 1, 3, 4, 2, 5).contiguous().reshape_as(weight)

paired = [(pack_pairs(w), scale, minimum) for w, scale, minimum in weights]
x = torch.randn(k, dtype=torch.bfloat16, device=device)
report = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), errors=[], times_us=[[], []])
def save():
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2))
def check(a,b):
    error = float((a-b).abs().max())
    report['errors'].append(error)
    save()
    assert torch.isfinite(a).all() and torch.equal(a,b), error
for original, transformed in zip(weights, paired):
    check(ops[0](*original,x,128),ops[1](*transformed,x,128))
graphs = []
for op, buffers in zip(ops, (weights, paired)):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(2):
            for w in buffers:
                y = op(*w,x,128)
    graphs.append((graph,y))
x.neg_()
for graph,y in graphs:
    graph.replay()
    check(ops[0](*weights[-1],x,128),y)
for graph, _ in graphs:
    for _ in range(12):
        graph.replay()
torch.cuda.synchronize()
for pair in range(8):
    for j in ((0,1) if pair%2==0 else (1,0)):
        start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(12):
            graphs[j][0].replay()
        end.record()
        end.synchronize()
        report['times_us'][j].append(start.elapsed_time(end)*1000/(18*12))
ratios = [a/b for a,b in zip(*report['times_us'])]
report.update(ratios=ratios,median_ratio=statistics.median(ratios),passed=True)
save()
