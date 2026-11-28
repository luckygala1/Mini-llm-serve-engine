"""Flash split-K on GPU-length compact gathering with the existing 16-token pages."""
import torch

from mini_llm.attention.fused_gather import gather_kv


def flash(q, k, v, layer, meta, cache, *, splits):
    assert q.shape == (1, 24, 256) and k.shape == v.shape == (1, 4, 256)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.is_cuda
    assert cache.config.block_size == 16
    cache.write(layer, k, v, meta.slot_mapping)
    pages = meta.block_table.shape[1]
    tok = 16 * pages
    keys, values = cache.get_layer_cache(layer)
    key = torch.empty((4, tok, 256), dtype=q.dtype, device=q.device)
    value = torch.empty_like(key)
    bias = torch.empty(4 * tok, dtype=q.dtype, device=q.device)
    q_offsets = torch.empty(5, dtype=torch.int32, device=q.device)
    kv_offsets = torch.empty_like(q_offsets)
    lengths = torch.empty(4, dtype=torch.int32, device=q.device)
    gather_kv[(4, pages)](
        keys, values, meta.block_table, meta.seq_lens, key, value, bias,
        4, 1, 256, 16, tok, 16, q_offsets, kv_offsets, lengths,
        VARLEN_QUERY_ROWS=1, num_warps=4,
    )
    out, *_ = torch.ops.aten._flash_attention_forward(
        q, key.transpose(0, 1), value.transpose(0, 1), q_offsets[:2], kv_offsets[:2],
        1, tok, 0.0, False, False, seqused_k=meta.seq_lens.to(torch.int32),
        num_splits=splits,
    )
    return out.view(1, 24, 256)
