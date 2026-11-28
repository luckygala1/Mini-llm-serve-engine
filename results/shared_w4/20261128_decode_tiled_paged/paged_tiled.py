"""Experimental direct paged GQA using prefix-max BF16 probability tiles."""
import torch
import triton
import triton.language as tl

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend


@triton.jit
def page_offsets(table, length, tile, tokens, dim, head, pages: tl.constexpr):
    t = tile * 128 + tokens
    page = t // 16
    block = tl.load(table + page, page < pages, other=-1)
    valid = (t < tl.load(length)) & (block >= 0)
    offset = ((block * 16 + t % 16) * 4 + head)[:, None] * 256 + dim[None, :]
    return offset, valid


@triton.jit
def tiled_qk(query, keys, table, length, scores, maxima,
             Q_STRIDE: tl.constexpr, PAGES: tl.constexpr, TILES: tl.constexpr):
    kv, tile = tl.program_id(0), tl.program_id(1)
    qrow = tl.arange(0, 16)
    tok, d = tl.arange(0, 128), tl.arange(0, 256)
    h = kv * 6 + qrow
    offset, valid = page_offsets(table, length, tile, tok, d, kv, PAGES)
    q = tl.load(query + h[:, None] * Q_STRIDE + d[None, :], qrow[:, None] < 6, other=0)
    k = tl.load(keys + offset, valid[:, None], other=0)
    score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 16.0)
    score = tl.where(valid[None, :], score, -float("inf"))
    row = h * TILES + tile
    tl.store(scores + row[:, None] * 128 + tok[None, :], score, qrow[:, None] < 6)
    tl.store(maxima + row, tl.max(score, 1), qrow < 6)


@triton.jit
def tiled_pv(values, table, length, scores, maxima, partial, sums, prefixes,
             PAGES: tl.constexpr, TILES: tl.constexpr, TPAD: tl.constexpr):
    kv, tile = tl.program_id(0), tl.program_id(1)
    qrow = tl.arange(0, 16)
    tok, d = tl.arange(0, 128), tl.arange(0, 256)
    h = kv * 6 + qrow
    prefix_idx = tl.arange(0, TPAD)
    prior = tl.load(maxima + h[:, None] * TILES + prefix_idx[None, :],
                    (qrow[:, None] < 6) & (prefix_idx[None, :] <= tile), other=-float("inf"))
    prefix = tl.max(prior, 1)
    row = h * TILES + tile
    score = tl.load(scores + row[:, None] * 128 + tok[None, :], qrow[:, None] < 6, other=-float("inf"))
    weights = tl.exp2(score - tl.where(prefix == -float("inf"), 0, prefix)[:, None])
    offset, valid = page_offsets(table, length, tile, tok, d, kv, PAGES)
    v = tl.load(values + offset, valid[:, None], other=0)
    out = tl.dot(weights.to(tl.bfloat16), v)
    tl.store(partial + row[:, None] * 256 + d[None, :], out, qrow[:, None] < 6)
    tl.store(sums + row, tl.sum(weights, 1), qrow < 6)
    tl.store(prefixes + row, prefix, qrow < 6)


@triton.jit
def merge_tiled(partial, sums, prefixes, out, TILES: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, 256)
    row = head * TILES
    prev = tl.full((), -float("inf"), tl.float32)
    acc = tl.full((256,), 0, tl.float32)
    denom = tl.full((), 0, tl.float32)
    for i in range(TILES):
        current = tl.load(prefixes + row + i)
        keep = tl.where(current == -float("inf"), 0.0, tl.exp2(prev - current))
        weight = tl.load(sums + row + i)
        value = tl.load(partial + (row + i) * 256 + d)
        acc = acc * keep + value
        denom = denom * keep + weight
        prev = current
    normalized = tl.div_rn(acc, tl.where(denom == 0, 1.0, denom))
    tl.store(out + head * 256 + d, normalized)


class TiledPagedAttention(GraphPagedAttentionBackend):
    """Isolated counterfactual for single-request BF16 GQA decode."""
    def _decode_attention(self, q, k, v, layer, meta, cache):
        assert q.shape == (1, 24, 256) and k.shape == v.shape == (1, 4, 256)
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert cache.config.block_size == 16 and meta.block_table.is_contiguous()
        assert q.stride(-1) == 1 and meta.block_table.shape[0] == 1
        cache.write(layer, k, v, meta.slot_mapping)
        keys, values = cache.get_layer_cache(layer)
        assert keys.is_contiguous() and values.is_contiguous()
        pages = meta.block_table.shape[1]
        tiles = triton.cdiv(pages, 8)
        assert 0 < tiles <= 64
        opts = dict(device=q.device, dtype=torch.float32)
        scores = torch.empty((24, tiles, 128), **opts)
        maxima = torch.empty((24, tiles), **opts)
        partial = torch.empty((24, tiles, 256), **opts)
        sums = torch.empty_like(maxima)
        prefixes = torch.empty_like(maxima)
        out = torch.empty((1, 24, 256), dtype=q.dtype, device=q.device)
        tiled_qk[(4, tiles)](q, keys, meta.block_table, meta.seq_lens, scores, maxima,
                              q.stride(1), pages, tiles, num_warps=4)
        tiled_pv[(4, tiles)](values, meta.block_table, meta.seq_lens, scores, maxima,
                              partial, sums, prefixes, pages, tiles, triton.next_power_of_2(tiles), num_warps=4)
        merge_tiled[(24,)](partial, sums, prefixes, out, tiles, num_warps=4)
        return out
