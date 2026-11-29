"""Compare the production QKV preparation with two ordered statistics candidates."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from exact_prepare import prepare
from mini_llm.ops.attention_decode_prepare import prepare as control
from mini_llm.ops.attention_decode_prepare import reference_stats


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000.0 * start.elapsed_time(end) / 32


def compare(reference, output):
    int_dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[reference.dtype]
    bad = int((~torch.isfinite(reference) | ~torch.isfinite(output)).count_nonzero())
    return dict(different=int((reference.view(int_dtype) != output.view(int_dtype)).count_nonzero()),
                nonfinite=bad, max_abs=None if bad else float((reference.float() - output.float()).abs().max()))


@torch.inference_mode()
def run(path):
    assert torch.cuda.get_device_capability() == (12, 0)
    generator = torch.Generator(device="cuda").manual_seed(509302)
    banks, eps = 16, 1e-6

    def random(shape):
        return torch.randn(shape, generator=generator, device="cuda")

    y = torch.empty((banks, 14336), device="cuda")
    weights = (0.08 * random((2, banks, 256))).to(torch.bfloat16)
    cos = torch.empty((banks, 1, 64), device="cuda", dtype=torch.bfloat16)
    sin = torch.empty_like(cos)
    freq = torch.exp2(torch.linspace(0, -7, 32, device="cuda"))
    columns = torch.arange(14336, device="cuda")
    exponents = ((columns % 17) - 8).float()

    def update(i):
        y.normal_(generator=generator).mul_((0.01, 0.125, 0.5, 1.0, 4.0, 32.0)[i % 6])
        if i % 4 == 1:
            y.mul_(torch.exp2(exponents))
        elif i % 4 == 2:
            y[:, 0::4] *= 0.015625
            y[:, 129::256] *= 16
        elif i % 4 == 3:
            y[0:2].zero_()
        phase = (128 + i * 127 + torch.arange(banks, device="cuda"))[:, None, None] * freq
        angle = torch.cat((phase, phase), -1)
        cos.copy_(angle.cos())
        sin.copy_(angle.sin())

    modes = ("control", "native_mean", "ordered")

    def invoke(mode, save_stats=False):
        rows = []
        for i in range(banks):
            args = (y[i], weights[0, i], weights[1, i], cos[i], sin[i], eps)
            if mode == "control":
                row = control(*args)
                if save_stats:
                    row += (torch.cat(reference_stats(y[i], eps)),)
            else:
                row = prepare(*args, mode=mode, save_stats=save_stats)
            rows.append(row)
        return rows

    update(0)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for mode in modes:
            invoke(mode)
            invoke(mode, save_stats=True)
    torch.cuda.current_stream().wait_stream(warm)

    graphs, outputs, pointers = {}, {}, {}
    for mode in modes:
        for save_stats in (False, True):
            key = (mode, save_stats)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[key] = invoke(mode, save_stats)
            graphs[key] = graph
            pointers[key] = [t.data_ptr() for row in outputs[key] for t in row]

    fields = ("q", "k", "v", "gate", "inverse_rms")
    checks = {mode: [] for mode in modes[1:]}
    for i in range(24):
        update(i)
        for graph in graphs.values():
            graph.replay()
        for key, rows in outputs.items():
            assert pointers[key] == [t.data_ptr() for row in rows for t in row]
        for mode in modes[1:]:
            steps = {}
            for saved in (False, True):
                checks_by_field = {}
                for j, field in enumerate(fields if saved else fields[:-1]):
                    reference = torch.stack([row[j] for row in outputs["control", saved]])
                    output = torch.stack([row[j] for row in outputs[mode, saved]])
                    checks_by_field[field] = compare(reference, output)
                steps["diagnostic" if saved else "timed"] = checks_by_field
            checks[mode].append(steps)
        print("QK_STATS_STEP", i + 1,
              {mode: {f: v["different"] for f, v in rows[-1]["diagnostic"].items()}
               for mode, rows in checks.items()}, flush=True)

    timings = {}
    for mode, rows in checks.items():
        if any(r["different"] or r["nonfinite"] for row in rows for fields_ in row.values() for r in fields_.values()):
            continue
        samples = {name: [] for name in ("control", mode)}
        for i in range(10):
            order = ("control", mode) if i % 2 == 0 else (mode, "control")
            for name in order:
                samples[name].append(measure(graphs[name, False]))
        drops = [100.0 * (1.0 - b / a) for a, b in zip(samples["control"], samples[mode], strict=True)]
        timings[mode] = dict(samples_us=samples, median_us={k: median(v) for k, v in samples.items()},
                             paired_drops_pct=drops, paired_drop_pct=median(drops),
                             wins=sum(d > 0 for d in drops))
    eligible = sorted((name for name, row in timings.items() if row["wins"] >= 8 and row["paired_drop_pct"] > 0),
                      key=lambda name: -timings[name]["paired_drop_pct"])
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  torch_git=torch.version.git_version, triton=triton.__version__, rotary_dim=64, banks=banks,
                  tested_fields=fields, checks=checks, timings=timings, eligible=eligible)
    with path.open("x") as handle:
        json.dump(report, handle, allow_nan=False, indent=2)
        handle.write("\n")
    print("QK_STATS_PROBE_COMPLETE", eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
