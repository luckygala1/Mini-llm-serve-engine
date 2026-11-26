import torch
import triton
import triton.language as tl

@triton.jit
def _unpack(q, scale, minimum, out, nbytes: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0,tile)
    mask = i < nbytes
    packed = tl.load(q+i,mask,other=0)
    s = tl.load(scale+i//64,mask,other=0).to(tl.float32)
    m = tl.load(minimum+i//64,mask,other=0).to(tl.float32)
    lo = tl.fma((packed & 15).to(tl.float32),s,m).to(tl.bfloat16)
    hi = tl.fma((packed >> 4).to(tl.float32),s,m).to(tl.bfloat16)
    tl.store(out+2*i,lo,mask)
    tl.store(out+2*i+1,hi,mask)

def unpack(p):
    assert (p.out_features,p.in_features,p.group_size)==(17408,5120,128)
    assert p.bias is None and p.qweight.is_contiguous() and p.scale.is_contiguous() and p.minimum.is_contiguous()
    y = torch.empty((p.out_features,p.in_features),device=p.qweight.device,dtype=torch.bfloat16)
    _unpack[(triton.cdiv(p.qweight.numel(),512),)](p.qweight,p.scale,p.minimum,y,p.qweight.numel(),512)
    return y

def project(p,x):
    y = torch.mm(x.reshape(-1,5120),unpack(p).T)
    return y.reshape(*x.shape[:-1],17408)
