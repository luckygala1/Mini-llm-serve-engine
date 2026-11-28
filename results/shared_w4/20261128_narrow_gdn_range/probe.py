"""Measure smaller ordered-FMA tiles on narrow GDN a/b AWQ weights."""
import argparse
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
from importlib.util import module_from_spec, spec_from_file_location

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
assert sha256(args.checkpoint) == MODEL_SHA
assert torch.cuda.get_device_capability() == (12, 0)
generator = torch.Generator(device="cuda").manual_seed(20261128)
spec = spec_from_file_location("gdn_narrow_unroll", args.binary)
module = module_from_spec(spec)
spec.loader.exec_module(module)
names = ("bn32", "bm8_bn16_u32")
functions = {name: extension(name) if name.startswith(("bn32","ordered")) else getattr(module,name)
             for name in names}
report = dict(model_sha256=MODEL_SHA, torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(), reverse=args.reverse, binary_sha256=sha256(args.binary), roles={})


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
    for role, shape in (("a", (48,5120)),("b", (48,5120))):
        arg_list = []
        selected = []
        for layer in (0,16,32,60):
            suffix=f".layers.{layer}.linear_attn.in_proj_{role}.weight_packed"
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
        for rows in (range(128, 1, -1) if args.reverse else range(2,129)):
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
            for pair in range(4):
                order = names if ((pair % 2 == 0) != args.reverse) else names[::-1]
                for name in order:
                    timings[name].append(measure(functions[name],inputs))
            results.append(dict(rows=rows, correctness=correctness, samples_ms=timings,
                                medians_ms={name:median(v) for name,v in timings.items()}))
        report["roles"][role]=dict(weights=selected, shape=shape, results=results)
Path("reverse.json" if args.reverse else "forward.json").write_text(json.dumps(report,indent=2)+"\n")
