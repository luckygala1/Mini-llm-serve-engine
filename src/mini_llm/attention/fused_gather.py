"""Pack paged BF16 KV and the known-valid mask for the existing SDPA call."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend


@triton.jit
def gather_kv(keys, values, table, length, key_out, value_out, mask,
              KV_HEADS: tl.constexpr, REPEAT: tl.constexpr, D: tl.constexpr,
              PAGE: tl.constexpr, TOKENS: tl.constexpr, TILE: tl.constexpr,
              q_offsets=None, kv_offsets=None, valid_lengths=None, VARLEN_QUERY_ROWS: tl.constexpr=0):
    q_head, chunk = tl.program_id(0), tl.program_id(1)
    token = chunk * TILE + tl.arange(0, TILE)
    d = tl.arange(0,D)
    block = tl.load(table + token // PAGE, token < TOKENS, other=-1)
    length_value = tl.load(length)
    valid = (token < length_value) & (block >= 0)
    physical = (block * PAGE + token % PAGE) * KV_HEADS + q_head // REPEAT
    src = physical[:, None] * D + d[None, :]
    dst = (q_head * TOKENS + token[:, None]) * D + d[None, :]
    active = (token < TOKENS)[:, None]
    k = tl.load(keys + src, valid[:, None], other=0)
    v = tl.load(values + src, valid[:, None], other=0)
    tl.store(key_out + dst, k, active)
    tl.store(value_out + dst, v, active)
    if VARLEN_QUERY_ROWS:
        tl.store(mask + q_head * TOKENS + token, tl.where(valid, 0.0, -float("inf")), token < TOKENS)
        if q_head == 0 and chunk == 0:
            group = tl.arange(0, 8)
            tl.store(q_offsets + group, group * VARLEN_QUERY_ROWS, group <= KV_HEADS)
            tl.store(kv_offsets + group, group * TOKENS, group <= KV_HEADS)
            # Preserve the all-masked terminal epilogue where the original
            # bucket has another tile. Eight entries satisfy bias alignment.
            end = tl.minimum(((length_value + 127) // 128) * 128 + 8, TOKENS)
            tl.store(valid_lengths + group, end, group < KV_HEADS)
    elif q_head == 0:
        tl.store(mask + token, valid, token < TOKENS)


COMPACT_KV_MIN_BUCKET_TOKENS = 2048
VARLEN_KV_MAX_BUCKET_TOKENS = 384


class FusedGatherAttention(GraphPagedAttentionBackend):
    """Gather directly into the contiguous GQA layout used by masked SDPA."""

    compact_kv = False
    varlen_kv = False
    paged_k8 = None

    def __init__(self, *, compact_kv=False, varlen_kv=False, split_attention_v=False, paged_k8=False):
        if split_attention_v and not compact_kv:
            raise ValueError("Attention V splitting requires Compact KV")
        if paged_k8 and not compact_kv:
            raise ValueError("Paged K8 Attention requires Compact KV")
        self.compact_kv = compact_kv
        self.varlen_kv = varlen_kv
        self.split_attention_v = split_attention_v
        self.paged_k8 = None
        if paged_k8:
            from mini_llm.attention.paged_k8 import load_paged_k8
            self.paged_k8 = load_paged_k8()

    def can_fuse_paged_k8_gate(self, metadata):
        return (self.paged_k8 is not None and metadata.is_prefill == [False]
                and metadata.block_table.shape[1] * 16 >= COMPACT_KV_MIN_BUCKET_TOKENS)

    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache, *, gate=None):
        if (q.shape != (1, 24, 256) or k.shape != (1, 4, 256) or v.shape != k.shape
                or not q.is_cuda or q.dtype != torch.bfloat16 or not k.dtype == v.dtype == q.dtype
                or kv_cache.config.block_size != 16):
            if gate is not None:
                raise ValueError("Fused Paged K8 gate requires the validated Shared-W4 cache")
            return super()._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        self.validate_decode_metadata(metadata)
        keys, values = kv_cache.get_layer_cache(layer_idx)
        if not (keys.is_contiguous() and values.is_contiguous()):
            if gate is not None:
                raise ValueError("Fused Paged K8 gate requires contiguous BF16 pages")
            return super()._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        if gate is not None and not self.can_fuse_paged_k8_gate(metadata):
            raise ValueError("Fused output gate requires the Paged K8 Decode route")
        kv_cache.write(layer_idx, k, v, metadata.slot_mapping)
        return self.attend_written_kv(q, keys, values, metadata, gate=gate)

    @staticmethod
    def validate_decode_metadata(metadata):
        if (metadata.block_table.ndim != 2 or metadata.block_table.shape[0] != 1
                or metadata.block_table.shape[1] == 0 or not metadata.block_table.is_contiguous()
                or metadata.seq_lens.shape != (1,) or metadata.slot_mapping.shape != (1,)):
            raise ValueError("Fused gather requires fixed single-request Decode metadata")

    def attend_written_kv(self, q, keys, values, metadata, *, gate=None):
        """Attend after the current token's physical slot has been written."""
        _, heads, dim = q.shape
        page, kv_heads = keys.shape[1:3]
        tokens = page * metadata.block_table.shape[1]
        if gate is not None and (page != 16 or not self.can_fuse_paged_k8_gate(metadata)):
            raise ValueError("Fused output gate requires the Paged K8 Decode route")
        if self.varlen_kv and tokens <= VARLEN_KV_MAX_BUCKET_TOKENS:
            return self._varlen_sdpa(q, keys, values, metadata, tokens)
        use_compact = self.compact_kv and tokens >= COMPACT_KV_MIN_BUCKET_TOKENS
        if use_compact and self.paged_k8 is not None:
            return self.paged_k8(q, keys, values, metadata, gate=gate)
        if use_compact and self.split_attention_v:
            return self._split_value_sdpa(q, keys, values, metadata, tokens)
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

    @staticmethod
    def _split_value_sdpa(q, keys, values, metadata, tokens):
        # Six queries share each physical KV head. Four logical heads read
        # disjoint V columns while broadcasting the original Q/K storage.
        kv_heads, query_rows, head_dim, page, splits = 4, 6, 256, 16, 4
        key = torch.empty((kv_heads, tokens, 1, head_dim), dtype=q.dtype, device=q.device)
        value = torch.empty_like(key)
        packed_bias = torch.empty((kv_heads, tokens), dtype=q.dtype, device=q.device)
        q_offsets = torch.empty(kv_heads + 1, dtype=torch.int32, device=q.device)
        kv_offsets = torch.empty_like(q_offsets)
        lengths = torch.empty(kv_heads, dtype=torch.int32, device=q.device)
        gather_kv[(kv_heads, tokens // page)](
            keys, values, metadata.block_table, metadata.seq_lens, key, value, packed_bias,
            kv_heads, 1, head_dim, page, tokens, page,
            q_offsets, kv_offsets, lengths, VARLEN_QUERY_ROWS=query_rows, num_warps=4,
        )
        query = q.reshape(kv_heads, query_rows, 1, head_dim).expand(-1, -1, splits, -1)
        key = key.expand(-1, -1, splits, -1)
        value = value.view(kv_heads, tokens, splits, head_dim // splits)
        bias = packed_bias[:, None, None, :].expand(-1, splits, query_rows, -1)
        out, *_ = torch.ops.aten._efficient_attention_forward(
            query, key, value, bias, None, None, None, None, 0.0, 0, False,
        )
        return out.view_as(q)

    @staticmethod
    def _varlen_sdpa(q, keys, values, metadata, tokens):
        _, heads, dim = q.shape
        kv_heads, page = 4, 16
        q_per_kv = heads // kv_heads
        key = torch.empty((1, kv_heads * tokens, 1, dim), dtype=q.dtype, device=q.device)
        value = torch.empty_like(key)
        packed_bias = torch.empty(kv_heads * tokens, dtype=q.dtype, device=q.device)
        q_offsets = torch.empty(kv_heads + 1, dtype=torch.int32, device=q.device)
        kv_offsets = torch.empty_like(q_offsets)
        lengths = torch.empty(kv_heads, dtype=torch.int32, device=q.device)
        gather_kv[(kv_heads, tokens // page)](
            keys, values, metadata.block_table, metadata.seq_lens, key, value, packed_bias,
            kv_heads, 1, dim, page, tokens, page,
            q_offsets, kv_offsets, lengths, VARLEN_QUERY_ROWS=q_per_kv, num_warps=4,
        )
        # The native op indexes logical batches even though its declared batch
        # size is one. Each logical batch shares the same key-validity mask.
        bias = packed_bias.as_strided((1, 1, heads, kv_heads * tokens), (0, 0, 0, 1))
        out, *_ = torch.ops.aten._efficient_attention_forward(
            q.unsqueeze(2), key, value, bias, q_offsets, kv_offsets, q_per_kv, tokens,
            0.0, 0, False, seqlen_k=lengths,
        )
        return out.view(1, heads, dim)
