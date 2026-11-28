"""Paired Q/O tile sweep on real 27B AWQ weights."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
assert sha256(args.checkpoint) == MODEL_SHA
assert torch.cuda.get_device_capability() == (12, 0)
generator = torch.Generator(device="cuda").manual_seed(20261128)
names = ("bn32", "ordered_bm32_bn32", "ordered_bm64_bn32")
functions = {name: extension(name) for name in names}
report = dict(model_sha256=MODEL_SHA, torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(), reverse=args.reverse, roles={})


def measure(fn, args):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(2):
        for arg in args:
            fn(*arg)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)/(2*len(args))


with safe_open(str(args.checkpoint), framework="pt", device="cpu") as tensors:
    keys = tensors.keys()
    for role, shape in (("q", (12288,5120)),("o", (5120,6144))):
        arg_list = []
        selected = []
        for layer in (3,19,39,63):
            suffix=f".layers.{layer}.self_attn.{role}_proj.weight_packed"
            key, = (key for key in keys if key.endswith(suffix))
            stem = key.removesuffix(".weight_packed")
            n,k = tensors.get_tensor(stem + ".weight_shape").tolist()
            assert (n,k)==shape
            q = tensors.get_tensor(key).contiguous().view(torch.uint8).cuda()
            s = tensors.get_tensor(stem + ".weight_scale").cuda()
            x = torch.randn((128,k), device="cuda", dtype=torch.bfloat16, generator=generator)
            arg_list.append((q,s,(-8*s.float()).bfloat16(),x,128))
            selected.append(stem)
        results = []
        for rows in (range(128,48,-1) if args.reverse else range(49,129)):
            inputs = [(q,s,m,x[:rows],g) for q,s,m,x,g in arg_list]
            correctness = {name:[] for name in names}
            for argument in inputs:
                ref = functions["bn32"](*argument)
                assert torch.isfinite(ref).all()
                for name, fn in functions.items():
                    candidate = fn(*argument)
                    assert torch.isfinite(candidate).all()
                    delta = candidate.float() - ref.float()
                    correctness[name].append(dict(bitwise_equal=torch.equal(candidate,ref),
                        max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/ref.float().norm()).item()))
            timings = {name:[] for name in names}
            orders = list(permutations(names))
            for order in reversed(orders) if args.reverse else orders:
                for name in order:
                    timings[name].append(measure(functions[name],inputs))
            results.append(dict(rows=rows, correctness=correctness, samples_ms=timings,
                                medians_ms={name:median(v) for name,v in timings.items()}))
        report["roles"][role]=dict(weights=selected, shape=shape, results=results)
Path("reverse.json" if args.reverse else "forward.json").write_text(json.dumps(report,indent=2)+"\n")
