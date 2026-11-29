"""Numerical and CUDA Graph timing probe of the Attention preparation stage."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from mini_llm.models.qwen3_5.ops import RMSNorm, apply_rotary
from qkv_prepare import prepare


def reference(y, q_norm, k_norm, cos, sin):
    q_raw, k_raw, v = y.to(torch.bfloat16).view(1, -1).split((12288, 1024, 1024), dim=-1)
    q, gate = q_raw.view(1, 24, 512).chunk(2, -1)
    q = apply_rotary(q_norm(q), cos, sin)
    k = apply_rotary(k_norm(k_raw.view(1, 4, 256)), cos, sin)
    return q, k, v.view(1, 4, 256), gate


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / 32


@torch.inference_mode()
def run(path):
    assert torch.cuda.get_device_capability() == (12, 0)
    g = torch.Generator(device="cuda").manual_seed(509256)
    def random(shape):
        return torch.randn(shape, generator=g, device="cuda")

    names = ("control", "fused", "native_stats")
    models = {}
    banks = 16
    eps = 1e-6
    y = random((banks, 14336))
    phases = random((banks, 1, 32))
    cos = torch.empty((banks, 1, 64), device="cuda", dtype=torch.bfloat16)
    sin = torch.empty_like(cos)
    for i in range(banks):
        q_norm = RMSNorm(256, eps).to("cuda", dtype=torch.bfloat16)
        k_norm = RMSNorm(256, eps).to("cuda", dtype=torch.bfloat16)
        q_norm.weight.copy_(random((256,)) * 0.1)
        k_norm.weight.copy_(random((256,)) * 0.1)
        models[i] = q_norm, k_norm

    def update(i):
        y.normal_(generator=g).mul_((0.125, 0.5, 1.0, 4.0)[i % 4])
        phases.normal_(generator=g)
        cos.copy_(torch.cat((phases.cos(), phases.cos()), dim=-1))
        sin.copy_(torch.cat((phases.sin(), phases.sin()), dim=-1))

    def invoke(name):
        rows = []
        for i, (q_norm, k_norm) in models.items():
            if name == "control":
                out = reference(y[i], q_norm, k_norm, cos[i], sin[i])
            else:
                out = prepare(y[i], q_norm.weight, k_norm.weight, cos[i], sin[i], eps,
                              native_stats=name == "native_stats")
            rows.append(out)
        return rows

    update(0)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for name in names:
            invoke(name)
    torch.cuda.current_stream().wait_stream(warm)
    graphs, outputs, pointers = {}, {}, {}
    for name in names:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[name] = invoke(name)
        graphs[name] = graph
        pointers[name] = [item.data_ptr() for row in outputs[name] for item in row]

    checks = {name: [] for name in names[1:]}
    for i in range(12):
        update(i)
        for graph in graphs.values():
            graph.replay()
        for name in names[1:]:
            diffs, maximum, nonfinite = [], [], []
            for field in range(4):
                a, b = (torch.stack([row[field] for row in outputs[key]]) for key in ("control", name))
                diffs.append(int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero()))
                bad = int((~torch.isfinite(a) | ~torch.isfinite(b)).count_nonzero())
                nonfinite.append(bad)
                maximum.append(float((a.float()-b.float()).abs().max()) if not bad else None)
            assert pointers[name] == [item.data_ptr() for row in outputs[name] for item in row]
            checks[name].append(dict(different=diffs, max_abs=maximum, nonfinite=nonfinite))
        print("ATTENTION_PREPARE_STEP", i + 1, {n: rows[-1]["different"] for n, rows in checks.items()},
              flush=True)

    qualified = [name for name, rows in checks.items()
                 if all(not any(row["different"] + row["nonfinite"]) for row in rows)]
    timings = {}
    for name in qualified:
        samples = {"control": [], name: []}
        for i in range(10):
            order = ("control", name) if i % 2 == 0 else (name, "control")
            for key in order:
                samples[key].append(measure(graphs[key]))
        drops = [100 * (1 - b/a) for a, b in zip(samples["control"], samples[name], strict=True)]
        timings[name] = dict(samples_us=samples, median_us={k: median(v) for k, v in samples.items()},
                             paired_drops_pct=drops, paired_drop_pct=median(drops),
                             wins=sum(d > 0 for d in drops))
    modes = sorted((name for name, row in timings.items() if row["wins"] >= 8 and row["paired_drop_pct"] > 0),
                   key=lambda name: -timings[name]["paired_drop_pct"])
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                  rotary_dim=64, banks=banks, tested_fields=["q", "k", "v", "gate"],
                  checks=checks, timings=timings, eligible=modes)
    with path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("ATTENTION_PREPARE_PROBE_COMPLETE", modes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
