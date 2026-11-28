"""Measure original-lane weight packing on the three heavy Shared-W4 GDN projections."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from torch.utils.cpp_extension import load

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256

SHAPES = {"in_proj_qkv": (10240,5120), "in_proj_z": (6144,5120), "out_proj": (5120,6144)}


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def errors(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    delta = actual.double() - expected.double()
    return dict(fp32_bitwise_equal=torch.equal(actual.view(torch.int32),expected.view(torch.int32)),
                bf16_mismatches=int((actual.bfloat16().view(torch.int16)!=expected.bfloat16().view(torch.int16)).sum()),
                max_abs=float(delta.abs().max()), relative_l2=float(delta.norm()/expected.double().norm()))


def measure(weights, roles, ops, stable, rng):
    n,k = SHAPES[roles]
    groups = k//128
    buffers = {name: [] for name in ops}
    names = sorted(s for s in weights.keys() if s.endswith(f".linear_attn.{roles}.weight_packed"))
    assert len(names)==48
    picked = [names[i] for i in (0,5,11,17,23,29,35,41,47)]
    for key in picked:
        stem = key.removesuffix(".weight_packed")
        q = weights.get_tensor(key).view(torch.uint8).cuda()
        scales = weights.get_tensor(stem+".weight_scale").cuda()
        minimum = (-8*scales.float()).bfloat16()
        assert q.shape == (n,k//2) and scales.shape == (n,groups)
        assert scales.dtype == torch.bfloat16 and torch.isfinite(scales).all()
        assert torch.equal(minimum.float(),-8*scales.float())
        base = q.view(n, groups, 2, 32)
        packed = base.transpose(2,3).contiguous()
        assert torch.equal(packed.transpose(2,3),base)
        pair_base = q.view(n//2,2,groups,2,32)
        pair = pair_base.permute(0,2,4,1,3).contiguous()
        assert torch.equal(pair.permute(0,3,1,4,2),pair_base)
        buffers["w4"].append((q,scales,minimum))
        for arm in ("lane_pack","lane_symmetric"):
            buffers[arm].append((packed.view_as(q),scales,minimum))
        buffers["lane_pair"].append((pair.view_as(q),scales,minimum))

    x = torch.randn((k,), generator=rng, dtype=torch.bfloat16,device="cuda")
    correctness = {}
    for arm,fn in ops.items():
        checks = []
        for a,b in zip(buffers[arm],buffers["w4"],strict=True):
            checks.append(errors(fn(*a,x,128),stable(*b,x,128)))
        if arm=="w4":
            assert all(c["fp32_bitwise_equal"] for c in checks)
        correctness[arm] = checks

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for arm,fn in ops.items():
            for w in buffers[arm]:
                fn(*w,x,128)
    torch.cuda.current_stream().wait_stream(side)
    graphs, outputs = {}, {}
    for arm,fn in ops.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(2):
                for w in buffers[arm]:
                    output = fn(*w,x,128)
        graphs[arm],outputs[arm] = graph,output
    x.copy_(-x.roll(113))
    expected = stable(*buffers["w4"][-1],x,128)
    replay = {}
    for arm,graph in graphs.items():
        graph.replay()
        replay[arm] = errors(outputs[arm],expected)
        for _ in range(8):
            graph.replay()

    arms = list(ops)
    us = {arm: [] for arm in ops}
    for i in range(12):
        shift = i % len(arms)
        order = arms[shift:]+arms[:shift]
        for arm in order:
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(12):
                graphs[arm].replay()
            b.record()
            b.synchronize()
            us[arm].append(a.elapsed_time(b)*1000/(24*len(picked)))

    paired = {arm: [100*(1-v/b) for v,b in zip(values,us["w4"],strict=True)] for arm,values in us.items()}
    return dict(shape=(n,k), matrices=picked, correctness=correctness, changed_input=replay,
                samples_us=us, median_us={n:median(w) for n,w in us.items()},
                paired_drops_pct=paired, median_paired_drop_pct={n:median(w) for n,w in paired.items()},
                wins={n:sum(x>0 for x in w) for n,w in paired.items()})


def main(args):
    assert not args.output.exists() and sha256(args.checkpoint)==MODEL_SHA
    assert torch.cuda.get_device_capability()==(12,0)
    source = Path(__file__).with_name("gdn_lane_pack.cu")
    mod = load(name="int4_gdn_lane_pack",sources=[str(source)],extra_cflags=["-O3"],
               extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"],verbose=True)
    ops = dict(w4=mod.int4_gemv_group128_w4,lane_pack=mod.lane_pack_w4,
               lane_symmetric=mod.lane_pack_symmetric_w4,lane_pair=mod.lane_pack_pair_w4)
    stable = extension("gemv_group128_w4")
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    report = dict(complete=False,model_sha256=MODEL_SHA,source_sha256=sha256(source),
                  extension_sha256=sha256(Path(mod.__file__)), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(),cases={})
    with safe_open(str(args.checkpoint),framework="pt",device="cpu") as weights:
        for role in SHAPES:
            report["cases"][role] = measure(weights,role,ops,stable,rng)
            save(args.output,report)
            print("CASE_COMPLETE",role,flush=True)
    report["complete"] = True
    save(args.output,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    with torch.inference_mode():
        main(parser.parse_args())
