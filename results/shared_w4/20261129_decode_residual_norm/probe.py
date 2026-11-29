"""Compare both retained outputs of the fused residual epilogue on 5090."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from mini_llm.ops.decode_rmsnorm import decode_rmsnorm
from residual_norm import residual_norm


def reference(x, projection, weight, eps):
    residual = x + projection.to(torch.bfloat16)
    return residual, decode_rmsnorm(residual, weight, eps)


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 32


@torch.inference_mode()
def run(path):
    assert torch.cuda.get_device_capability() == (12, 0)
    g = torch.Generator(device="cuda").manual_seed(5095120)
    banks = 128

    def random(shape, dtype):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=g)

    shape = (banks, 1, 5120)
    x = random(shape, torch.bfloat16)
    projection = random(shape, torch.float32)
    weight = random((banks, 5120), torch.bfloat16)
    weight.mul_(0.125)
    eps = 1e-6
    arms = {"control": reference, "candidate": residual_norm}

    def invoke(fn):
        return [fn(a, b, w, eps) for a, b, w in zip(x, projection, weight, strict=True)]

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for fn in arms.values():
            invoke(fn)
    torch.cuda.current_stream().wait_stream(warm)
    graphs, outputs, addresses = {}, {}, {}
    for mode, fn in arms.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = invoke(fn)
        graphs[mode], outputs[mode] = graph, out
        addresses[mode] = [t.data_ptr() for pair in out for t in pair]

    checks = []
    for step in range(14):
        x.normal_(generator=g).mul_((0.125, 1, 4, 8)[step % 4])
        projection.normal_(generator=g).mul_((2, 0.125, 8, 1)[step % 4])
        if step == 12:
            projection.copy_(-x.float())
        if step == 13:
            x.zero_()
            projection.zero_()
        for graph in graphs.values():
            graph.replay()
        different, max_abs, nonfinite = [], [], []
        for index in range(2):
            a, b = (torch.stack([row[index] for row in outputs[mode]]) for mode in arms)
            different.append(int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero()))
            bad = int((~torch.isfinite(a) | ~torch.isfinite(b)).count_nonzero())
            nonfinite.append(bad)
            max_abs.append(float((a.float()-b.float()).abs().max()) if not bad else None)
        assert all(addresses[mode] == [t.data_ptr() for pair in out for t in pair] for mode, out in outputs.items())
        checks.append(dict(different=different, nonfinite=nonfinite, max_abs=max_abs))
        print("RESIDUAL_NORM_STEP", step+1, different, nonfinite, flush=True)
    exact = all(not any(row["different"] + row["nonfinite"]) for row in checks)
    samples = {name: [] for name in arms}
    if exact:
        for i in range(10):
            order = tuple(arms) if i % 2 == 0 else tuple(reversed(arms))
            for name in order:
                samples[name].append(measure(graphs[name]))
    drops = [100 * (1 - b / a) for a, b in zip(samples["control"], samples["candidate"], strict=True)]
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                  banks=banks, tested_fields=["residual", "normalized"], checks=checks,
                  exact=exact, samples_us=samples, paired_drops_pct=drops)
    if drops:
        report.update(median_us={k: median(v) for k, v in samples.items()},
                      paired_drop_pct=median(drops), wins=sum(d > 0 for d in drops))
    with path.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print("RESIDUAL_NORM_PROBE_COMPLETE", exact, report.get("paired_drop_pct"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
