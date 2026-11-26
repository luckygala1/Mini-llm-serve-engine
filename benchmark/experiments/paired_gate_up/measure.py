"""Isolated fixed-shape experiment; outputs stay FP32 in both graphs."""
import ctypes
import json
import os
import statistics
import sys

import torch
from mini_llm.ops.int4_linear import extension

torch.manual_seed(27)
N, K = 17408, 5120
dev = "cuda"
def weights():
    return (torch.randint(256, (N, K//2), device=dev, dtype=torch.uint8),
            torch.rand((N, K//128), device=dev, dtype=torch.bfloat16),
            torch.randn((N, K//128), device=dev, dtype=torch.bfloat16))

x = torch.randn(K, device=dev, dtype=torch.bfloat16)
pairs = [(weights(), weights()) for _ in range(9)]
mode = os.environ.get("PAIR_MODE", "shared")
assert mode in ("shared", "stacked")
stacked = {id(pair): tuple(torch.cat(ws, dim=0) for ws in zip(*pair))
           for pair in pairs} if mode == "stacked" else {}
vec4 = extension("gemv_group128_vec4")
lib = ctypes.CDLL(sys.argv[1])
launch = lib.launch
launch.argtypes = [ctypes.c_void_p] * 10
launch.restype = ctypes.c_int

def call(pair, paired):
    if paired and mode == "stacked":
        return vec4(*stacked[id(pair)], x, 128).split(N)
    if paired:
        g,u = (torch.empty(N, device=dev, dtype=torch.float32) for _ in range(2))
        tensors = (*pair[0], *pair[1], x, g, u)
        code = launch(*(t.data_ptr() for t in tensors), torch.cuda.current_stream().cuda_stream)
        assert code == 0, code
        return g,u
    return tuple(vec4(*w, x, 128) for w in pair)

errors = []
def check(outputs, refs):
    for t,r in zip(outputs, refs, strict=True):
        assert torch.isfinite(t).all() and torch.equal(t,r), (float((t-r).abs().max()),float((t-r).norm()/r.norm()),int((t!=r).sum()))
        errors.append(float((t-r).abs().max()))

for pair in pairs:
    check(call(pair, True), call(pair, False))
graphs = []
for paired in (False, True):
    for pair in pairs:
        call(pair, paired)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(2):
            for pair in pairs:
                last = call(pair, paired)
    graphs.append((graph,last))
x.neg_()
for graph,last in graphs:
    graph.replay()
    check(last, call(pairs[-1], False))
def measure(graph):
    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(12):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/(12*18)

times = [[],[]]
for i in range(8):
    for j in ((0,1) if i%2==0 else (1,0)):
        times[j].append(measure(graphs[j][0]))
ratios = [a/b for a,b in zip(*times)]
result = dict(mode=mode,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              baseline_us=times[0],paired_us=times[1],ratios=ratios,
              max_abs=max(errors),median_ratio=statistics.median(ratios))
print(json.dumps(result,indent=2))
