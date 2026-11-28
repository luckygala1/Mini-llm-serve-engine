"""Measure BF16 Tensor Core potential on the largest shared-checkpoint Prefill roles."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
from torch.nn import functional as F

from mini_llm.ops.int4_linear import Int4Linear, extension
from workload import MODEL_SHA, sha256
from unpack import unpack

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
args = parser.parse_args()
assert sha256(args.checkpoint) == MODEL_SHA
assert torch.cuda.get_device_capability() == (12, 0)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
gen = torch.Generator(device="cuda").manual_seed(20261128)
report = dict(model_sha256=MODEL_SHA, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cases={})
ordered = extension("ordered_bm64_bn32")
arms = ("bm64", "dense_cached", "dense_materialized", "fused_unpack_bf16")


def measure(fn):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(4):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / 4


with safe_open(str(args.checkpoint), framework="pt", device="cpu") as tensors:
    keys = tensors.keys()
    for role in ("gate", "up", "down"):
        pattern = f".layers.0.mlp.{role}_proj.weight_packed"
        key, = (key for key in keys if key.endswith(pattern))
        name = key.removesuffix(".weight_packed")
        n, k = tensors.get_tensor(name + ".weight_shape").tolist()
        q = tensors.get_tensor(key).contiguous().view(torch.uint8).cuda()
        s = tensors.get_tensor(name + ".weight_scale").cuda()
        layer = Int4Linear(q, s, (-8*s.float()).bfloat16(), (n, k), 128, backend="cuda")
        x = torch.randn((128,k), device="cuda", dtype=torch.bfloat16, generator=gen)
        w = layer.dequantize().bfloat16()
        assert torch.equal(w, unpack(q, s, layer.minimum))
        methods = {
            "bm64": lambda: ordered(q, s, layer.minimum, x, 128),
            "fused_unpack_bf16": lambda: F.linear(x, unpack(q, s, layer.minimum)),
            "dense_cached": lambda: F.linear(x, w),
            "dense_materialized": lambda: F.linear(x, layer.dequantize().bfloat16()),
        }
        reference = methods["bm64"]()
        cached = methods["dense_cached"]()
        actual = methods["dense_materialized"]()
        assert all(torch.isfinite(y).all() for y in (reference, cached, actual))
        assert torch.equal(cached, actual)
        assert torch.equal(cached, methods["fused_unpack_bf16"]())
        delta = (cached.float() - reference.float()).double()
        relative = (delta.norm() / reference.double().norm()).item()
        assert relative < 0.01, (role, relative)
        times = {arm: [] for arm in arms}
        for order in list(permutations(arms)):
            for arm in order:
                times[arm].append(measure(methods[arm]))
        report["cases"][role] = dict(weight=name, shape=[128,n,k], finite=True,
            equal_to_bm64=torch.equal(cached, reference), max_abs=delta.abs().max().item(),
            relative_l2=relative, cached_bf16_weight_bytes=w.numel()*w.element_size(),
            samples_ms=times, median_ms={arm:median(values) for arm,values in times.items()})
Path("fused.json").write_text(json.dumps(report,indent=2)+"\n")
