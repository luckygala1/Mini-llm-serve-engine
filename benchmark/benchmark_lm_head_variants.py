"""Compare three GEMVs on one real checkpoint LM head with BF16 adapter output."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
from types import SimpleNamespace

import torch

from benchmark_int4_gemv import capture, check_outputs, measure
from mini_llm.models.qwen3_5.loader import local_file, read_tensor
from mini_llm.ops.int4_linear import extension


def run(checkpoint):
    assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip()
    assert torch.cuda.mem_get_info()[0] >= 3*1024**3
    index = (checkpoint/"quantized_index.json").read_bytes()
    meta = json.loads(index)["tensors"]["lm_head.weight"]
    assert meta["shape"] == [248320,5120] and meta["group_size"] == 128
    sidecar = local_file(checkpoint, meta["file"])
    weights = [read_tensor(sidecar, meta[k], "cuda") for k in ("qweight","scale","min")]
    gen = torch.Generator(device="cuda").manual_seed(271)
    x = torch.randn(5120, device="cuda", dtype=torch.bfloat16, generator=gen)
    inputs = (*weights, x, 128)
    fns = {k: extension(k) for k in ("gemv_warp_reduce","gemv_group128_w4","gemv_group128_vec4")}
    quality = []
    for _ in range(3):
        x.normal_(generator=gen)
        metrics = check_outputs(torch, fns, inputs)
        heads = {k:fn(*inputs).bfloat16() for k,fn in fns.items()}
        ref = heads["gemv_warp_reduce"]
        metrics["adapter_outputs"] = {k:dict(top1=int(v.argmax()), unequal=int((v!=ref).sum()),
                                              max_abs=float((v.float()-ref.float()).abs().max()))
                                      for k,v in heads.items()}
        quality.append(metrics)
    args = SimpleNamespace(warmup=4, graph_calls=4, replays=8)
    graphs = {k:capture(torch, lambda *inp, fn=fn:fn(*inp).bfloat16(), [inputs], args)
              for k,fn in fns.items()}
    trials = []
    for order in list(itertools.permutations(fns))*2:
        times = {k:measure(torch, graphs[k][0], args) for k in order}
        trials.append(dict(order=order, adapter_us=times))
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                checkpoint=str(checkpoint), checkpoint_index_sha256=hashlib.sha256(index).hexdigest(),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                head_file=meta["file"],seed=271,quality=quality,trials=trials,
                median_us={k:statistics.median(t["adapter_us"][k] for t in trials) for k in fns})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with a.output.open("x") as out:
        json.dump(run(a.checkpoint),out,indent=2)
