"""Time the same gate/up weights as two row views or as a single stacked W4 projection."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_llm.ops.int4_linear import extension


def measure():
    assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader"]).strip()
    assert torch.cuda.mem_get_info()[0] > 3 * 1024**3
    n, k, calls, replays = 17408, 5120, 36, 8
    gen = torch.Generator(device="cuda").manual_seed(411)
    op = extension("gemv_group128_w4")
    weights = []
    for _ in range(9):
        q = torch.randint(256, (2*n, k//2), device="cuda", dtype=torch.uint8, generator=gen)
        s = (torch.rand(2*n, k//128, device="cuda", generator=gen)*0.02 + 0.005).bfloat16()
        m = (-7.5*s.float()).bfloat16()
        gate = (q[:n], s[:n], m[:n])
        up = (q[n:], s[n:], m[n:])
        weights.append(((q,s,m), gate, up))
    x = torch.randn(k, device="cuda", dtype=torch.bfloat16, generator=gen)

    def project(mode, wt):
        both, gate, up = wt
        if mode == "stacked":
            return op(*both, x, 128).split(n)
        return op(*gate, x, 128), op(*up, x, 128)

    modes = ["separate", "stacked"]
    graphs, outputs = {}, {}
    for mode in modes:
        for wt in weights:
            project(mode, wt)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[mode] = [project(mode, weights[i % len(weights)]) for i in range(calls)]
        graphs[mode] = graph
    for _ in range(2):
        x.normal_(generator=gen)
        for mode in modes:
            graphs[mode].replay()
        for left, right in zip(outputs["separate"], outputs["stacked"]):
            for a,b in zip(left,right):
                assert a.dtype == b.dtype == torch.float32
                assert torch.isfinite(a).all() and torch.equal(a.view(torch.int32), b.view(torch.int32))
    trials = []
    for pair in range(10):
        order = modes if pair % 2 == 0 else modes[::-1]
        result = {}
        for mode in order:
            for _ in range(3):
                graphs[mode].replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[mode].replay()
            end.record()
            end.synchronize()
            result[mode] = start.elapsed_time(end)*1000 / (calls*replays)
        trials.append(dict(pair=pair+1, order=order, us_per_gate_up=result,
                           ratio=result["separate"]/result["stacked"]))
    lib = Path(importlib.import_module("mini_llm.ops._int4_gemv_group128").__file__)
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                extension_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(), n=n,k=k,
                seed=411,weight_pairs=len(weights),graph_calls=calls,replays=replays,
                finite=True,bitwise_equal=True,checked_inputs=2,trials=trials,
                median_ratio=statistics.median(t["ratio"] for t in trials))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    with cli.parse_args().output.open("x") as out:
        json.dump(measure(), out, indent=2)
