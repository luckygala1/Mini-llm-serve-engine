"""Measure old and packed Conv over 48 independent initialized GDN states."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from conv_pack import conv_pack
from mini_llm.ops.gdn_conv_update import fused_conv_update


def eager_parts(projection, state, weight):
    qkv, z = projection.to(torch.bfloat16).split((10240, 6144))
    y = fused_conv_update(qkv.view(1, 10240, 1), state, weight)
    q, k, v = (p.view(1, 1, -1, 128) for p in y.view(-1).split((2048, 2048, 6144)))
    return q.repeat_interleave(3, dim=2), k.repeat_interleave(3, dim=2), v, z.view(48, 128)


def timed(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 20


@torch.inference_mode()
def run(path):
    gpu = torch.cuda.get_device_name()
    assert torch.cuda.get_device_capability() == (12, 0)
    generator = torch.Generator(device="cuda").manual_seed(509128)
    def random(shape, dtype):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    layers = 48
    inputs = random((layers, 16384), torch.float32)
    weights = random((layers, 10240, 1, 4), torch.bfloat16)
    seed = random((layers, 1, 10240, 4), torch.bfloat16)
    functions = dict(control=eager_parts, packed=conv_pack)
    states = {name: seed.clone() for name in functions}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for arm, function in functions.items():
            for x, state, w in zip(inputs, states[arm], weights, strict=True):
                function(x, state, w)
    torch.cuda.current_stream().wait_stream(side)

    graphs, output, pointers = {}, {}, {}
    for arm, function in functions.items():
        states[arm].copy_(seed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = [function(x, state, w) for x, state, w in zip(inputs, states[arm], weights, strict=True)]
        graphs[arm] = graph
        output[arm] = out
        pointers[arm] = ([tensor.data_ptr() for row in out for tensor in row], states[arm].data_ptr())

    checks = []
    for step in range(12):
        inputs.normal_(generator=generator).mul_(0.125 if step < 4 else (1.0 if step < 8 else 4.0))
        for graph in graphs.values():
            graph.replay()
        diffs, nonfinite = [], []
        for idx in range(5):
            a, b = [torch.stack([row[idx] for row in output[arm]]) if idx != 4 else states[arm]
                    for arm in functions]
            nonfinite.append(int((~torch.isfinite(a) | ~torch.isfinite(b)).count_nonzero()))
            diffs.append(int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero()))
        for arm in functions:
            assert pointers[arm] == ([tensor.data_ptr() for row in output[arm] for tensor in row],
                                     states[arm].data_ptr())
        checks.append(dict(different=diffs, nonfinite=nonfinite))
        print("CONV_PACK_PROBE_CHECK", step + 1, diffs, nonfinite, flush=True)
    exact = all(not any(row["different"] + row["nonfinite"]) for row in checks)
    samples = {arm: [] for arm in functions}
    if exact:
        for i in range(10):
            for arm in tuple(functions) if i % 2 == 0 else tuple(reversed(functions)):
                samples[arm].append(timed(graphs[arm]))
    drops = [100.0 * (1 - b / a) for a, b in zip(samples["control"], samples["packed"], strict=True)]
    report = dict(gpu=gpu, torch=str(torch.__version__), triton=triton.__version__,
                  checked_fields=["q", "k", "v", "z", "state"], banks=layers, exact=exact, checks=checks,
                  timings_us=samples, paired_drops_pct=drops)
    if drops:
        report.update(median_us={arm: median(rows) for arm, rows in samples.items()},
                      paired_drop_pct=median(drops), wins=sum(d > 0 for d in drops))
    with path.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print("CONV_PACK_PROBE_COMPLETE", exact, report.get("paired_drop_pct"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
