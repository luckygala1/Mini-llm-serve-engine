"""Keep the native BF16 SDPA math, using GPU valid-K lengths and packed GQA."""
import torch
import triton
import triton.language as tl

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend


@triton.jit
def pack_valid_kv(keys, values, block_table, seq_len, key_out, value_out, q_offsets,
                   kv_offsets, valid_lengths, PAGES: tl.constexpr):
    kv, page = tl.program_id(0), tl.program_id(1)
    length = tl.load(seq_len)
    block = tl.load(block_table + page)
    i, d = tl.arange(0,16), tl.arange(0,256)
    t = page*16+i
    active = (block >= 0) & (t < length)
    src = ((block*16+i[:,None])*4+kv)*256 + d[None,:]
    dst = ((kv*PAGES*16+t[:,None])*256)+d[None,:]
    key = tl.load(keys+src, active[:,None], other=0)
    value = tl.load(values+src, active[:,None], other=0)
    tl.store(key_out+dst,key)
    tl.store(value_out+dst,value)
    if kv == 0 and page == 0:
        g = tl.arange(0,8)
        tl.store(q_offsets+g, g*6, g<5)
        tl.store(kv_offsets+g, g*PAGES*16, g<5)
        tl.store(valid_lengths+g, length, g<4)


class RaggedSdpa(GraphPagedAttentionBackend):
    def _decode_attention(self, q,k,v,layer,meta,cache):
        assert q.shape==(1,24,256) and k.shape==v.shape==(1,4,256)
        assert q.is_cuda and q.dtype==k.dtype==v.dtype==torch.bfloat16
        assert q.stride(-1)==1 and cache.config.block_size==16
        assert meta.block_table.shape[0]==1 and meta.block_table.is_contiguous()
        cache.write(layer,k,v,meta.slot_mapping)
        keys,values=cache.get_layer_cache(layer)
        pages=meta.block_table.shape[1]
        tok=16*pages
        key=torch.empty((1,4*tok,1,256),dtype=q.dtype,device=q.device)
        value=torch.empty_like(key)
        q_offsets=torch.empty((5,),device=q.device,dtype=torch.int32)
        kv_offsets=torch.empty_like(q_offsets)
        lengths=torch.empty((4,),device=q.device,dtype=torch.int32)
        pack_valid_kv[(4,pages)](keys,values,meta.block_table,meta.seq_lens,key,value,
                                 q_offsets,kv_offsets,lengths,pages,num_warps=4)
        out,*_=torch.ops.aten._efficient_attention_forward(
            q.unsqueeze(2),key,value,None,q_offsets,kv_offsets,6,tok,0.0,0,False,seqlen_k=lengths)
        return out.view(1,24,256)
