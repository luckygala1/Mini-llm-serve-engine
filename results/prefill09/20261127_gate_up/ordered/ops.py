from pathlib import Path
from torch.utils.cpp_extension import load

ordered = load('prefill09_ordered', [str(Path(__file__).with_name('ordered.cu'))],
               extra_cuda_cflags=['-O3','-lineinfo'], verbose=True)

def project(p,x):
    y = ordered.ordered_bn32(p.qweight,p.scale,p.minimum,x.reshape(-1,5120).contiguous(),128)
    return y.reshape(*x.shape[:-1],17408)
