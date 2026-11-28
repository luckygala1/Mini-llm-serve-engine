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
    token = chunk * TILE + tl.arange(0, TILE)
    d = tl.arange(0,D)
    block = tl.load(table + token // PAGE, token < TOKENS, other=-1)
    valid = (token < tl.load(length)) & (block >= 0)
    physical = (block * PAGE + token % PAGE) * KV_HEADS + q_head // REPEAT
    src = physical[:, None] * D + d[None, :]
    dst = (q_head * TOKENS + token[:, None]) * D + d[None, :]
    active = (token < TOKENS)[:, None]
    k = tl.load(keys + src, valid[:, None], other=0)
    v = tl.load(values + src, valid[:, None], other=0)
    tl.store(key_out + dst, k, active)
    tl.store(value_out + dst, v, active)
    if q_head == 0:
        tl.store(mask + token, valid, token < TOKENS)


COMPACT_KV_MIN_BUCKET_TOKENS = 2048


class FusedGatherAttention(GraphPagedAttentionBackend):
    """Gather directly into the contiguous GQA layout used by masked SDPA."""

    def __init__(self, *, compact_kv=False):
        self.compact_kv = compact_kv

    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache):
        if (q.shape != (1, 24, 256) or k.shape != (1, 4, 256) or v.shape != k.shape
                or not q.is_cuda or q.dtype != torch.bfloat16 or not k.dtype == v.dtype == q.dtype
                or kv_cache.config.block_size != 16):
            return super()._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        if (metadata.block_table.ndim != 2 or metadata.block_table.shape[0] != 1
                or metadata.block_table.shape[1] == 0 or not metadata.block_table.is_contiguous()
                or metadata.seq_lens.shape != (1,) or metadata.slot_mapping.shape != (1,)):
            raise ValueError("Fused gather requires fixed single-request Decode metadata")
        _, heads, dim = q.shape
        kv_heads = k.shape[1]
        keys, values = kv_cache.get_layer_cache(layer_idx)
        if not (keys.is_contiguous() and values.is_contiguous()):
            return super()._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        kv_cache.write(layer_idx, k, v, metadata.slot_mapping)
        page = kv_cache.config.block_size
        tokens = page * metadata.block_table.shape[1]
        use_compact = self.compact_kv and tokens >= COMPACT_KV_MIN_BUCKET_TOKENS
        groups = kv_heads if use_compact else heads
        key = torch.empty((1, groups, tokens, dim), device=q.device, dtype=q.dtype)
        value = torch.empty_like(key)
        allowed = torch.empty((1, 1, 1, tokens), device=q.device, dtype=torch.bool)
        tile = 16
        gather_kv[(groups, triton.cdiv(tokens, tile))](
            keys, values, metadata.block_table, metadata.seq_lens, key, value,
            allowed, kv_heads, groups // kv_heads, dim, page, tokens, tile, num_warps=4,
        )
        # Rows of a query group attend independently to the same KV head.
        query = (q.reshape(1, groups, heads // groups, dim) if use_compact
                 else q.transpose(0, 1).unsqueeze(0))
        output = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=allowed, dropout_p=0.0, is_causal=False,
        )
        if use_compact:
            return output.reshape(1, heads, dim)
        return output.squeeze(0).transpose(0, 1)
