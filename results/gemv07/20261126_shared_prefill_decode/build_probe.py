from pathlib import Path
from torch.utils.cpp_extension import load
paired_bn32 = load('gemv07_paired_bn32', [str(Path(__file__).with_name('paired_bn.cu'))],
                   extra_cuda_cflags=['-O3','-lineinfo'], verbose=True).paired_bn32
