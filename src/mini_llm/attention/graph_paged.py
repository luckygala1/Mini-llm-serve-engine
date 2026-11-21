"""Fixed-bucket, GPU-indexed paged Attention for single-token decode.

This is a *capture-compatible reference path*, not fused paged Attention.
Prefill and multi-token/batched requests continue through the established
NaivePagedAttentionBackend. The existing model/weight math is unchanged.

For a replayable decode step, the caller must keep q/k/v and all relevant
metadata storages fixed, then update their contents in place between replays.
The path does not read CUDA scalars back to Python or branch on sequence length.
This backend computes one layer's Attention. DecodeGraphSession owns capture
and replay of the full model; no CUDA Graph is created in this file.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .naive import NaivePagedAttentionBackend


class GraphPagedAttentionBackend(NaivePagedAttentionBackend):
    """Opt-in Eager-compatible backend with a capture-safe decode subpath."""

    def forward(self, q, k, v, layer_idx, metadata, kv_cache):
        """Dispatch one layer's Q/K/V to decode Attention or the eager fallback."""
        # These are host-side *static* metadata/shape predicates. A captured
        # graph only replays the single-token path, not this Python branch.
        if (q.shape[0] != 1 or len(metadata.seq_ids) != 1
                or metadata.is_prefill != [False]):
            return super().forward(q, k, v, layer_idx, metadata, kv_cache)
        return self._decode_attention(q, k, v, layer_idx, metadata, kv_cache)

    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache):
        """One layer's Attention: q [1,Hq,D], k/v [1,Hkv,D] -> [1,Hq,D].

        Q/K/V projections and output projection live in PagedAttention.forward.
        The fixed width of metadata.block_table is the Graph context bucket.
        Only contents of seq_lens, slot_mapping and block_table vary per step.
        """
        if (q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or
                q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1 or
                k.shape != v.shape or q.shape[-1] != k.shape[-1]):
            raise ValueError("Graph paged decode expects q/k/v [1,heads,head_dim]")
        if (metadata.block_table.ndim != 2 or metadata.block_table.shape[0] != 1
                or metadata.block_table.shape[1] == 0 or
                metadata.seq_lens.shape != (1,) or
                metadata.slot_mapping.shape != (1,)):
            raise ValueError("Graph paged decode requires fixed single-request metadata")
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError("Query heads must be a multiple of KV heads")

        # The new token must be visible to its own attention computation.
        # KVCacheManager.write performs GPU index_copy_ into the preallocated pool.
        kv_cache.write(layer_idx, k, v, metadata.slot_mapping)
        k_pool, v_pool = kv_cache.get_layer_cache(layer_idx)
        block_size = kv_cache.config.block_size

        # Fully GPU-resident block IDs; -1 is temporarily mapped to valid block
        # zero. Padded/unwritten positions are masked and zeroed below.
        ids = metadata.block_table[0].to(torch.long).clamp_min(0)
        k_hist = k_pool.index_select(0, ids).flatten(0, 1)
        v_hist = v_pool.index_select(0, ids).flatten(0, 1)
        bucket_tokens = k_hist.shape[0]

        # No .item()/.tolist(): the mask responds to GPU sequence-length and
        # block-table contents on each replay with identical tensor shapes.
        valid_length = (torch.arange(bucket_tokens, device=q.device,
                                     dtype=metadata.seq_lens.dtype)
                        < metadata.seq_lens[0])
        valid_block = metadata.block_table[0].ge(0).repeat_interleave(block_size)
        allowed = valid_length & valid_block

        query = q.transpose(0, 1).unsqueeze(0)       # [1,Hq,1,D]
        key = k_hist.transpose(0, 1).unsqueeze(0)    # [1,Hkv,bucket,D]
        value = v_hist.transpose(0, 1).unsqueeze(0)

        # The allocated KV pool uses torch.empty; masked positions can contain
        # arbitrary bits (including NaNs). Zero these lanes before SDPA to avoid
        # a masked-out NaN contaminating the output on some kernels.
        bad = ~allowed.view(1, 1, bucket_tokens, 1)
        key = key.masked_fill(bad, 0)
        value = value.masked_fill(bad, 0)

        # GQA reference implementation. This materializes repeated KV heads;
        # a later paged kernel can avoid both repetition and full-page gather.
        repeat = query.shape[1] // key.shape[1]
        if repeat != 1:
            key = key.repeat_interleave(repeat, dim=1)
            value = value.repeat_interleave(repeat, dim=1)

        attention_mask = allowed.view(1, 1, 1, bucket_tokens)
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=0.0, is_causal=False,
        )
        return output.squeeze(0).transpose(0, 1)  # [1,Hq,D]
