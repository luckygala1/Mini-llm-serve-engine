"""Vary native SDPA's tile-level parallelism with the same paged BF16 KV."""
import torch

from mini_llm.attention.fused_gather import gather_kv

VARIANTS = {
    "v4_q6": (4, 6),
    "v8_q6": (8, 6),
    "v16_q6": (16, 6),
    "v32_q6": (32, 6),
    "v4_q3": (4, 3),
    "v4_q2": (4, 2),
    "v4_q1": (4, 1),
    "v8_q3": (8, 3),
    "v8_q2": (8, 2),
}


def packed_sdpa(q, keys, values, meta, *, value_splits, query_rows):
    kv_heads, heads_per_kv, head_dim, page = 4, 6, 256, 16
    pages = meta.block_table.shape[1]
    tokens = page * pages
    num_groups = heads_per_kv // query_rows
    logical_heads = value_splits * num_groups
    width = head_dim // value_splits

    key = torch.empty((kv_heads, tokens, 1, head_dim), dtype=q.dtype, device=q.device)
    value = torch.empty_like(key)
    bias = torch.empty((kv_heads, tokens), dtype=q.dtype, device=q.device)
    q_offsets = torch.empty(kv_heads + 1, dtype=torch.int32, device=q.device)
    kv_offsets = torch.empty_like(q_offsets)
    lengths = torch.empty(kv_heads, dtype=torch.int32, device=q.device)
    gather_kv[(kv_heads, pages)](
        keys, values, meta.block_table, meta.seq_lens, key, value, bias,
        kv_heads, 1, head_dim, page, tokens, page,
        q_offsets, kv_offsets, lengths, VARLEN_QUERY_ROWS=heads_per_kv, num_warps=4,
    )

    if num_groups == 1:
        query = q.reshape(kv_heads, heads_per_kv, 1, head_dim).expand(-1, -1, value_splits, -1)
        value = value.view(kv_heads, tokens, value_splits, width)
    else:
        query = q.view(kv_heads, num_groups, query_rows, head_dim).transpose(1, 2)
        query = query.repeat_interleave(value_splits, dim=2)
        value = value.view(kv_heads, tokens, value_splits, width).repeat(1, 1, num_groups, 1)
    key = key.expand(-1, -1, logical_heads, -1)
    bias = bias[:, None, None, :].expand(-1, logical_heads, query_rows, -1)
    output, *_ = torch.ops.aten._efficient_attention_forward(
        query, key, value, bias, None, None, None, None, 0.0, 0, False,
    )
    return output.view(kv_heads, query_rows, num_groups, head_dim).transpose(1, 2).reshape_as(q)


def candidate_decode(q, k, v, layer, meta, cache, name):
    value_splits, query_rows = VARIANTS[name]
    cache.write(layer, k, v, meta.slot_mapping)
    keys, values = cache.get_layer_cache(layer)
    return packed_sdpa(q, keys, values, meta, value_splits=value_splits, query_rows=query_rows)
