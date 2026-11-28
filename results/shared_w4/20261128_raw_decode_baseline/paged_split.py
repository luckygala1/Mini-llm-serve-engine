"""Experimental two-kernel, page-indexed GQA decode for BF16 on RTX 5090."""
import torch
import triton
import triton.language as tl

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend


@triton.jit
def split_scores(query, k_pool, v_pool, table, length, partial, scores,
                 QH: tl.constexpr, QS: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr,
                 PAGE: tl.constexpr, PAGES: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr):
    h, split = tl.program_id(0), tl.program_id(1)
    k_head = h // (QH // KVH)
    d = tl.arange(0, D)
    token = split*TILE + tl.arange(0, TILE)
    seq_len = tl.load(length)
    page = token // PAGE
    block = tl.load(table+page, page < PAGES, other=-1)
    valid = (block >= 0) & (token < seq_len)
    output = (h*SPLITS + split)*D + d
    score = h*SPLITS + split
    if tl.sum(valid.to(tl.int32), 0) > 0:
        q = tl.load(query + h*QS+d).to(tl.float32)
        offsets = ((block*PAGE + token%PAGE)*KVH + k_head)[:, None]*D + d[None, :]
        keys = tl.load(k_pool + offsets, valid[:, None], other=0).to(tl.float32)
        logits = tl.sum(keys*q[None,:], 1) * (D ** -0.5)
        masked = tl.where(valid, logits, -float("inf"))
        biggest = tl.max(masked, 0)
        e = tl.exp(masked - biggest)
        denom = tl.sum(e, 0)
        values = tl.load(v_pool + offsets, valid[:, None], other=0).to(tl.float32)
        local = tl.sum(values*e[:, None], 0)/denom
        tl.store(partial+output, local)
        tl.store(scores+score, biggest + tl.log(denom))
    else:
        tl.store(partial+output, 0.0)
        tl.store(scores+score, -float("inf"))


@triton.jit
def merge_scores(partial, scores, result, D: tl.constexpr, SPLITS: tl.constexpr,
                 SPLIT_PAD: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0,SPLIT_PAD)
    d = tl.arange(0,D)
    logs = tl.load(scores + h*SPLITS+i, i < SPLITS, other=-float("inf"))
    weights = tl.exp(logs-tl.max(logs,0))
    values = tl.load(partial + (h*SPLITS+i[:,None])*D+d[None,:],
                     i[:,None]<SPLITS, other=0)
    out = tl.sum(values*weights[:,None], 0)/tl.sum(weights, 0)
    tl.store(result+h*D+d, out)


class SplitPagedAttention(GraphPagedAttentionBackend):
    """Retain the existing Eager Prefill and KV write paths."""

    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache):
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
        _, heads, dim = q.shape
        kv_heads = k.shape[1]
        assert q.stride(-1) == 1 and heads % kv_heads == 0 and dim in (64,128,256)
        assert metadata.block_table.shape[0] == 1 and metadata.block_table.is_contiguous()
        kv_cache.write(layer_idx, k, v, metadata.slot_mapping)
        k_pool, v_pool = kv_cache.get_layer_cache(layer_idx)
        assert k_pool.is_contiguous() and v_pool.is_contiguous()
        page, pages = kv_cache.config.block_size, metadata.block_table.shape[1]
        tile = 32
        splits = triton.cdiv(page*pages, tile)
        assert 0 < splits <= 128
        partial = torch.empty((heads,splits,dim), dtype=torch.float32, device=q.device)
        scores = torch.empty((heads,splits), dtype=torch.float32, device=q.device)
        out = torch.empty((1,heads,dim), dtype=q.dtype, device=q.device)
        split_scores[(heads,splits)](q,k_pool,v_pool,metadata.block_table,metadata.seq_lens,partial,scores,
            heads,q.stride(1),kv_heads,dim,page,pages,splits,tile,num_warps=4)
        merge_scores[(heads,)](partial,scores,out,dim,splits,triton.next_power_of_2(splits),num_warps=4)
        return out
