"""Run native CUTLASS SDPA with more CTAs while broadcasting physical KV heads."""
import torch
import triton

from mini_llm.attention.fused_gather import gather_kv


def native(q, k, v, layer, meta, cache, *, heads_per_kv, splits=None):
    assert q.shape == (1, 24, 256) and k.shape == v.shape == (1, 4, 256)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.is_cuda
    assert cache.config.block_size == 16 and 6 % heads_per_kv == 0
    cache.write(layer, k, v, meta.slot_mapping)
    pages = meta.block_table.shape[1]
    tok = 16 * pages
    keys, values = cache.get_layer_cache(layer)
    key = torch.empty((4, tok, 1, 256), dtype=q.dtype, device=q.device)
    value = torch.empty_like(key)
    # The gather path emits aligned additive bias and packs four physical heads.
    packed_bias = torch.empty(4 * tok, dtype=q.dtype, device=q.device)
    q_offsets = torch.empty(5, dtype=torch.int32, device=q.device)
    kv_offsets = torch.empty_like(q_offsets)
    lengths = torch.empty(4, dtype=torch.int32, device=q.device)
    gather_kv[(4, pages)](
        keys, values, meta.block_table, meta.seq_lens, key, value, packed_bias,
        4, 1, 256, 16, tok, 16, q_offsets, kv_offsets, lengths,
        VARLEN_QUERY_ROWS=6, num_warps=4,
    )
    query_rows = 6 // heads_per_kv
    query = q.reshape(4, heads_per_kv, query_rows, 256).transpose(1, 2)
    bias = packed_bias.view(4, 1, 1, tok).expand(-1, heads_per_kv, query_rows, -1)
    extra = {} if splits is None else {"num_splits_key": splits}
    out, *_ = torch.ops.aten._efficient_attention_forward(
        query, key.expand(-1, -1, heads_per_kv, -1),
        value.expand(-1, -1, heads_per_kv, -1), bias,
        None, None, None, None, 0.0, 0, False, **extra,
    )
    return out.transpose(1, 2).reshape(1, 24, 256)
