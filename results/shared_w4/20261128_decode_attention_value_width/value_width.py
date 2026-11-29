"""Test splitting V output dimensions across native SDPA CTAs."""
import torch

def split_value_views(q, key, value, packed_bias, value_splits):
    """Share Q and K storage and assign contiguous V columns per logical head."""
    tokens = key.shape[1]
    query = q.reshape(4, 6, 1, 256).expand(-1, -1, value_splits, -1)
    keys = key.expand(-1, -1, value_splits, -1)
    values = value.view(4, tokens, value_splits, 256 // value_splits)
    bias = packed_bias[:, None, None, :].expand(-1, value_splits, 6, -1)
    return query, keys, values, bias


def native_value_width(q, k, v, layer, meta, cache, *, value_splits):
    if q.shape != (1, 24, 256) or k.shape != (1, 4, 256) or v.shape != k.shape:
        raise ValueError("Expected the Shared-W4 Decode Q/K/V geometry")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Expected BF16 Q/K/V")
    if cache.config.block_size != 16 or value_splits not in (1, 2, 4):
        raise ValueError("Expected 16-token KV pages and one, two or four value splits")

    from mini_llm.attention.fused_gather import gather_kv

    cache.write(layer, k, v, meta.slot_mapping)
    keys, values = cache.get_layer_cache(layer)
    pages = meta.block_table.shape[1]
    tokens = pages * 16
    key = torch.empty((4, tokens, 1, 256), dtype=q.dtype, device=q.device)
    value = torch.empty_like(key)
    packed_bias = torch.empty((4, tokens), dtype=q.dtype, device=q.device)
    offsets = torch.empty(5, dtype=torch.int32, device=q.device)
    kv_offsets = torch.empty_like(offsets)
    lengths = torch.empty(4, dtype=torch.int32, device=q.device)
    gather_kv[(4, pages)](
        keys, values, meta.block_table, meta.seq_lens, key, value, packed_bias,
        4, 1, 256, 16, tokens, 16, offsets, kv_offsets, lengths,
        VARLEN_QUERY_ROWS=6, num_warps=4,
    )
    query, key, value, bias = split_value_views(q, key, value, packed_bias, value_splits)
    output, *_ = torch.ops.aten._efficient_attention_forward(
        query, key, value, bias, None, None, None, None, 0.0, 0, False,
    )
    return output.view(1, 24, 256)
