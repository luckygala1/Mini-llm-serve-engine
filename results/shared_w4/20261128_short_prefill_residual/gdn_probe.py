"""Compare existing exact GDN tiles on real INT4 weights at the two profiled lengths."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256


def measure(fn, inputs):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(4):
        for values in inputs:
            fn(*values)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / (4 * len(inputs))


@torch.inference_mode()
def run(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    assert torch.cuda.get_device_capability() == (12, 0)
    generator = torch.Generator(device="cuda").manual_seed(20261128)
    variants = ("ordered_bn32", "ordered_bm32_bn32", "ordered_bm64_bn32")
    functions = {name: extension(name) for name in variants}
    report = dict(model_sha256=MODEL_SHA, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), roles={})
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as tensors:
        for role, shape, baseline in (
            ("in_proj_qkv", (10240, 5120), "ordered_bm32_bn32"),
            ("in_proj_z", (6144, 5120), "ordered_bn32"),
            ("out_proj", (5120, 6144), "ordered_bm32_bn32"),
        ):
            weights, cases = [], {}
            inputs = []
            for layer in (0, 16, 32, 48):
                suffix = f".layers.{layer}.linear_attn.{role}.weight_packed"
                key, = (key for key in tensors.keys() if key.endswith(suffix))
                stem = key.removesuffix(".weight_packed")
                n, k = tensors.get_tensor(stem + ".weight_shape").tolist()
                assert (n, k) == shape
                q = tensors.get_tensor(key).contiguous().view(torch.uint8).cuda()
                s = tensors.get_tensor(stem + ".weight_scale").cuda()
                x = torch.randn((97, k), device="cuda", dtype=torch.bfloat16, generator=generator)
                inputs.append((q, s, (-8*s.float()).bfloat16(), x, 128))
                weights.append(stem)
            for rows in (49, 97):
                values = [(q,s,m,x[:rows],g) for q,s,m,x,g in inputs]
                for value in values:
                    ref = functions[baseline](*value)
                    assert torch.isfinite(ref).all()
                    for name, fn in functions.items():
                        actual = fn(*value)
                        assert actual.dtype == ref.dtype and torch.equal(actual, ref), (role, rows, name)
                samples = {name: [] for name in variants}
                for order in permutations(variants):
                    for name in order:
                        samples[name].append(measure(functions[name], values))
                drops = {name: [100*(1-b/a) for a,b in zip(samples[baseline], times)]
                         for name, times in samples.items()}
                cases[rows] = dict(baseline=baseline, all_equal=True, samples_ms=samples,
                    median_ms={name:median(s) for name,s in samples.items()},
                    paired_drop_pct={name:median(s) for name,s in drops.items()},
                    wins={name:sum(value > 0 for value in s) for name,s in drops.items()})
            report["roles"][role] = dict(shape=shape, weights=weights, cases=cases)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    run(args)
