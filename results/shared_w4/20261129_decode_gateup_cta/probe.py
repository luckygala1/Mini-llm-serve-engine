"""Test Gate/Up CTA row count and streaming loads on actual INT4 model weights."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median

import torch
from torch.utils.cpp_extension import load

from mini_llm.ops import _int4_gemv_group128, int4_linear
from workload import MODEL_SHA, sha256


LAB = Path(__file__).resolve().parent
NAMES = ("rows2", "rows4", "rows8", "rows2_cg", "rows4_cg")


def load_helpers():
    path = LAB.parent / "20261129_decode_mlp_schedule" / "probe.py"
    spec = spec_from_file_location("mlp_schedule_probe_helpers", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def orders(names):
    for direction in (names, names[::-1]):
        for shift in range(len(names)):
            yield direction[shift:] + direction[:shift]


def stat(samples, production):
    drops = [100 * (1 - value / base) for value, base in zip(samples, production, strict=True)]
    return dict(median_us=median(samples), samples_us=samples, paired_drops_pct=drops,
                paired_drop_pct=median(drops), wins=sum(drop > 0 for drop in drops))


@torch.inference_mode()
def run(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    assert torch.cuda.get_device_capability() == (12, 0)
    extension = load(name="gateup_cta_probe", sources=[str(LAB / "gateup_cta.cu")],
                     extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo", "--ptxas-options=-v"],
                     verbose=True)
    ops = {"production": int4_linear.extension("gemv_group128_vec4_paired_gate_up")}
    ops.update({name: getattr(extension, name) for name in NAMES})
    helper = load_helpers()
    buffers = helper.load_weights(args.checkpoint, "gate_up")
    rng = torch.Generator(device="cuda").manual_seed(50905120)
    input = torch.randn(5120, device="cuda", dtype=torch.bfloat16, generator=rng)
    alternate = -input.roll(113)
    accuracy = {name: [] for name in NAMES}
    for index, data in enumerate((input, alternate)):
        for layer, weights in zip(helper.LAYERS, buffers, strict=True):
            expected = ops["production"](*weights, data, 128)
            for name in NAMES:
                actual = ops[name](*weights, data, 128)
                result = helper.compare(expected, actual)
                accuracy[name].append(dict(input=index, layer=layer, **result))
    eligible = [name for name in NAMES if all(row["fp32_bitwise_equal"] for row in accuracy[name])]

    names = ("production", *eligible)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for name in names:
            for weights in buffers:
                ops[name](*weights, input, 128)
    torch.cuda.current_stream().wait_stream(side)

    graphs = {}
    outputs = {}
    for name in names:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(2):
                for weights in buffers:
                    out = ops[name](*weights, input, 128)
        graphs[name] = graph
        outputs[name] = out
    input.copy_(alternate)
    expected = ops["production"](*buffers[-1], input, 128)
    replay = {}
    for name in names:
        graphs[name].replay()
        replay[name] = helper.compare(expected, outputs[name])
        for _ in range(6):
            graphs[name].replay()
    torch.cuda.synchronize()

    names = tuple(name for name in names if replay[name]["fp32_bitwise_equal"])
    schedule = list(orders(names))
    times = {name: [] for name in names}
    for order in schedule:
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / (20 * len(buffers)))

    timings = {name: stat(values, times["production"]) for name, values in times.items()}
    report = dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  shape=[34816, 5120], physical_layout="adjacent_rows", layer_ids=helper.LAYERS,
                  model_sha256=MODEL_SHA, source_sha256=sha256(LAB / "gateup_cta.cu"),
                  production_so_sha256=sha256(Path(_int4_gemv_group128.__file__)),
                  candidate_so_sha256=sha256(Path(extension.__file__)), candidate_so_path=extension.__file__,
                  accuracy=accuracy, changed_input=replay, measurement_order=schedule, timings=timings)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, summary in timings.items():
        print("GATEUP_CTA", name, summary["median_us"], summary["paired_drop_pct"], summary["wins"], flush=True)
    print("GATEUP_CTA_PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    run(args)
