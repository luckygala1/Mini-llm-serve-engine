"""Paired Graph timing of the two-output CTA mapping with identical per-row arithmetic."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from torch.utils.cpp_extension import load

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256


@torch.inference_mode()
def run(args):
    assert sha256(args.checkpoint) == MODEL_SHA
    assert torch.cuda.get_device_capability() == (12,0)
    source = Path(__file__).with_name("rowpair.cu")
    ext = load(name="int4_group128_rowpair_probe", sources=[str(source)],
               extra_cflags=["-O3"], extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"],
               verbose=True)
    official = extension("gemv_group128_vec4_symmetric")
    arms = (ext.int4_gemv_group128_vec4_symmetric,ext.int4_gemv_symmetric_rowpair)
    generator = torch.Generator(device="cuda").manual_seed(20261128)
    report = dict(model_sha256=MODEL_SHA, source_sha256=sha256(source),
                  extension_sha256=sha256(Path(ext.__file__)), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), complete=False, cases={})

    with safe_open(str(args.checkpoint),framework="pt",device="cpu") as weights:
        names = weights.keys()
        for case, roles, shape in (("stacked_gate_up",("gate_proj","up_proj"),(34816,5120)),
                                   ("down",("down_proj",),(5120,17408))):
            n,k = shape
            buffers = []
            for index in (0,7,15,23,31,39,47,55,63):
                stems = [next(s for s in names if s.endswith(
                    f".layers.{index}.mlp.{r}.weight_packed")).removesuffix(".weight_packed")
                    for r in roles]
                q = torch.cat([weights.get_tensor(s+".weight_packed") for s in stems]).view(torch.uint8).cuda()
                scale = torch.cat([weights.get_tensor(s+".weight_scale") for s in stems]).cuda()
                minimum = (-8*scale.float()).bfloat16()
                assert q.shape == (n,k//2) and scale.shape == (n,k//128)
                assert torch.isfinite(scale).all() and torch.equal(minimum.float(), -8*scale.float())
                buffers.append((q,scale,minimum))
            x = torch.randn(k,device="cuda",dtype=torch.bfloat16,generator=generator)
            checked = []
            for i,weights_i in enumerate(buffers):
                orig = official(*weights_i,x,128)
                base,new = (op(*weights_i,x,128) for op in arms)
                assert torch.isfinite(orig).all() and torch.equal(orig,base)
                checked.append(torch.equal(base,new))
                assert checked[-1], (case,i,(base-new).abs().max().item())
            graphs = []
            for op in arms:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(2):
                        for weight in buffers:
                            out = op(*weight,x,128)
                graphs.append((graph,out))
            x.neg_()
            expected = official(*buffers[-1],x,128)
            for graph,out in graphs:
                graph.replay()
                assert torch.equal(expected,out)
            for graph,_ in graphs:
                for _ in range(8):
                    graph.replay()
            torch.cuda.synchronize()
            micros = ([],[])
            for pair in range(12):
                for arm in ((0,1) if pair%2==0 else (1,0)):
                    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(10):
                        graphs[arm][0].replay()
                    end.record()
                    end.synchronize()
                    micros[arm].append(start.elapsed_time(end)*1000/(len(buffers)*20))
            drops = [100*(1-b/a) for a,b in zip(*micros)]
            report["cases"][case] = dict(shape=shape, bitwise_equal=checked, graph_changed_input=True,
                baseline_us=median(micros[0]), candidate_us=median(micros[1]),
                median_paired_drop_pct=median(drops), wins=sum(x>0 for x in drops),
                pair_drops_pct=drops, times_us=micros)
            print(case,report["cases"][case]["median_paired_drop_pct"],flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    assert not args.output.exists()
    run(args)
