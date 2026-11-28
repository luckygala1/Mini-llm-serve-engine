"""Measure sustained GPU read throughput with working sets beyond L2."""
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl


@triton.jit
def stream_read(src, checksum, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0,BLOCK)
    value = tl.load(src+i)
    tl.store(checksum+tl.program_id(0), tl.sum(value, 0))


def main():
    torch.manual_seed(20261128)
    device = torch.cuda.get_device_properties(0)
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    cases = {}
    for size_mib in (256,512,1024):
        count = size_mib*1024**2//4
        data = torch.randint(0, 65536,(count,),dtype=torch.int32,device="cuda",generator=rng)
        for block in (2048,4096,8192):
            check = torch.empty(count//block,dtype=torch.int32,device="cuda")

            def launch():
                stream_read[(count//block,)](data,check,block,num_warps=8)

            launch()
            for j in (0,check.numel()//2,check.numel()-1):
                assert check[j].item() == data[j*block:(j+1)*block].sum().item()

            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
            for _ in range(10):
                graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(7):
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(32):
                    graph.replay()
                b.record()
                b.synchronize()
                samples.append(a.elapsed_time(b)/32)
            cases[f"{size_mib}/{block}"] = dict(size_bytes=count*4,
                checksum_bytes=check.numel()*4, millis=samples,
                logical_read_gb_s=(count*4)/median(samples)/1e6)
    Path("stream_read.json").write_text(json.dumps(dict(gpu=device.name,torch=str(torch.__version__),
        triton=triton.__version__, capability=torch.cuda.get_device_capability(),cases=cases),indent=2)+"\n")


if __name__=="__main__":
    main()
