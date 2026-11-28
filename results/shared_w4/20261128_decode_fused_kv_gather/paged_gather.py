"""Pack paged BF16 KV and the known-valid mask for the existing SDPA call."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend


@triton.jit
def gather_kv(keys, values, table, length, key_out, value_out, mask,
              KV_HEADS: tl.constexpr, REPEAT: tl.constexpr, D: tl.constexpr,
              PAGE: tl.constexpr, TOKENS: tl.constexpr, TILE: tl.constexpr):
    q_head, chunk = tl.program_id(0), tl.program_id(1)
    token = chunk*TILE + tl.arange(0,TILE)
    d = tl.arange(0,D)
    block = tl.load(table + token//PAGE, token<TOKENS, other=-1)
    valid = (token<tl.load(length)) & (block>=0)
    src = ((block*PAGE + token%PAGE)*KV_HEADS + q_head//REPEAT)[:,None]*D + d[None,:]
    dst = (q_head*TOKENS + token[:,None])*D + d[None,:]
    k = tl.load(keys + src, valid[:,None], other=0)
    v = tl.load(values + src, valid[:,None], other=0)
    tl.store(key_out + dst,k,(token<TOKENS)[:,None])
    tl.store(value_out + dst,v,(token<TOKENS)[:,None])
    if q_head == 0:
        tl.store(mask+token,valid,token<TOKENS)


class FusedGatherAttention(GraphPagedAttentionBackend):
    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache):
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
        _, heads, dim = q.shape
        kv_heads = k.shape[1]
        assert heads > kv_heads and heads % kv_heads == 0 and dim in (64,128,256)
        assert metadata.block_table.shape[0] == 1 and metadata.block_table.is_contiguous()
        kv_cache.write(layer_idx,k,v,metadata.slot_mapping)
        keys, values = kv_cache.get_layer_cache(layer_idx)
        assert keys.is_contiguous() and values.is_contiguous()
        page = kv_cache.config.block_size
        tokens = page * metadata.block_table.shape[1]
        shape = (1,heads,tokens,dim)
        key = torch.empty(shape,device=q.device,dtype=q.dtype)
        value = torch.empty_like(key)
        allowed = torch.empty((1,1,1,tokens),device=q.device,dtype=torch.bool)
        tile = 16
        gather_kv[(heads,triton.cdiv(tokens,tile))](keys,values,metadata.block_table,metadata.seq_lens,
            key,value,allowed,kv_heads,heads//kv_heads,dim,page,tokens,tile,num_warps=4)
        output = F.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),key,value,
            attn_mask=allowed,dropout_p=0.0,is_causal=False)
        return output.squeeze(0).transpose(0,1)
