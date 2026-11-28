"""Experimental direct paged GQA using prefix-max BF16 probability tiles."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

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
             Q_STRIDE: tl.constexpr, PAGES: tl.constexpr, TILES: tl.constexpr, QK_STEP: tl.constexpr):
    kv, tile = tl.program_id(0), tl.program_id(1)
    qrow = tl.arange(0, 16)
    tok = tl.arange(0, 128)
    h = kv * 6 + qrow
    score = tl.full((16, 128), 0.0, tl.float32)
    for start in range(0, 256, QK_STEP):
        d = start + tl.arange(0, QK_STEP)
        offset, valid = page_offsets(table, length, tile, tok, d, kv, PAGES)
        q = tl.load(query + h[:, None] * Q_STRIDE + d[None, :], qrow[:, None] < 6, other=0)
        k = tl.load(keys + offset, valid[:, None], other=0)
        score = tl.dot(q, tl.trans(k), score)
    table_id = tile * 8 + tok // 16
    block = tl.load(table + table_id, table_id < PAGES, other=-1)
    valid = (tile * 128 + tok < tl.load(length)) & (block >= 0)
    score *= 1.4426950408889634 / 16.0
    score = tl.where(valid[None, :], score, -float("inf"))
    row = h * TILES + tile
    tl.store(scores + row[:, None] * 128 + tok[None, :], score, qrow[:, None] < 6)
    tl.store(maxima + row, tl.max(score, 1), qrow < 6)


@triton.jit
def exp2(x, LIBDEVICE: tl.constexpr):
    if LIBDEVICE:
        return libdevice.exp2(x)
    return tl.exp2(x)


@triton.jit
def ordered_tile_sums(score_ptr, prefix, qrow, LIBDEVICE: tl.constexpr):
    # Four column warps per 128-key tile. Each quad distributes pairs of
    # the eight m16n8 columns across four lanes, then shuffles XOR 1 and 2.
    lane = tl.arange(0, 16)
    column = 32 * (lane // 4) + 2 * (lane % 4)
    serial = tl.full((16, 16), 0.0, tl.float32)
    for offset in tl.static_range(0, 32, 8):
        for j in tl.static_range(2):
            score = tl.load(score_ptr[:, None] + (column+offset+j)[None, :],
                            qrow[:, None] < 6, other=-float("inf"))
            serial += exp2(score - prefix[:, None], LIBDEVICE)
    even, odd = tl.split(tl.reshape(serial, (16, 4, 2, 2)))
    pair_left, pair_right = tl.split(even + odd)
    return pair_left + pair_right


@triton.jit
def tiled_pv(values, table, length, scores, maxima, partial, sums, prefixes,
             PAGES: tl.constexpr, TILES: tl.constexpr, TPAD: tl.constexpr,
             ORDER: tl.constexpr, LIBDEVICE: tl.constexpr, PV_STEP: tl.constexpr):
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
    safe_prefix = tl.where(prefix == -float("inf"), 0, prefix)
    weights = exp2(score - safe_prefix[:, None], LIBDEVICE)
    if PV_STEP == 128:
        offset, valid = page_offsets(table, length, tile, tok, d, kv, PAGES)
        v = tl.load(values + offset, valid[:, None], other=0)
        out = tl.dot(weights.to(tl.bfloat16), v)
    else:
        out = tl.full((16, 256), 0.0, tl.float32)
        for start in range(0, 128, PV_STEP):
            part = start + tl.arange(0, PV_STEP)
            fragments = tl.load(scores + row[:, None] * 128 + part[None, :],
                                qrow[:, None] < 6, other=-float("inf"))
            p = exp2(fragments - safe_prefix[:, None], LIBDEVICE).to(tl.bfloat16)
            offset, valid = page_offsets(table, length, tile, part, d, kv, PAGES)
            v = tl.load(values + offset, valid[:, None], other=0)
            out = tl.dot(p, v, out)
    tl.store(partial + row[:, None] * 256 + d[None, :], out, qrow[:, None] < 6)
    if ORDER:
        warp_sums = ordered_tile_sums(scores + row * 128, safe_prefix, qrow, LIBDEVICE)
        tl.store(sums + row[:, None] * 4 + tl.arange(0, 4)[None, :],
                 warp_sums, qrow[:, None] < 6)
    else:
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


@triton.jit
def merge_ordered(partial, sums, prefixes, out, TILES: tl.constexpr,
                  ORDER: tl.constexpr, EPILOGUE: tl.constexpr, LIBDEVICE: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, 256)
    row = head * TILES
    prev = tl.full((), -float("inf"), tl.float32)
    acc = tl.full((256,), 0, tl.float32)
    denom = tl.full((), 0, tl.float32)
    for i in range(TILES):
        current = tl.load(prefixes + row + i)
        keep = tl.where(current == prev, 1.0, exp2(prev-current, LIBDEVICE))
        denom *= keep
        if ORDER:
            for warp in tl.static_range(4):
                denom += tl.load(sums + 4*(row+i) + warp)
        else:
            denom += tl.load(sums + row+i)
        value = tl.load(partial + (row+i)*256 + d)
        if EPILOGUE:
            inverse = tl.where(i == TILES-1, tl.div_rn(1.0, tl.where(denom == 0, 1.0, denom)), 1.0)
            beta = inverse * keep
            acc = tl.fma(inverse, value, beta * acc)
        else:
            acc = tl.fma(acc, keep, value)
        prev = current
    if not EPILOGUE:
        acc = tl.div_rn(acc, tl.where(denom == 0, 1.0, denom))
    tl.store(out + head*256 + d, acc)


class TiledPagedAttention(GraphPagedAttentionBackend):
    """Isolated counterfactual for single-request BF16 GQA decode."""
    def __init__(self, *, order=False, epilogue=False, lib_exp=False, qk_step=256, pv_step=128):
        self.order = order
        self.epilogue = epilogue
        self.lib_exp = lib_exp
        self.qk_step = qk_step
        self.pv_step = pv_step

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
        sums = torch.empty((24, tiles, 4), **opts) if self.order else torch.empty_like(maxima)
        prefixes = torch.empty_like(maxima)
        out = torch.empty((1, 24, 256), dtype=q.dtype, device=q.device)
        tiled_qk[(4, tiles)](q, keys, meta.block_table, meta.seq_lens, scores, maxima,
                              q.stride(1), pages, tiles, self.qk_step, num_warps=4)
        tiled_pv[(4, tiles)](values, meta.block_table, meta.seq_lens, scores, maxima,
                              partial, sums, prefixes, pages, tiles, triton.next_power_of_2(tiles),
                              self.order, self.lib_exp, self.pv_step, num_warps=4)
        if self.order or self.epilogue or self.lib_exp:
            merge_ordered[(24,)](partial, sums, prefixes, out, tiles,
                                 self.order, self.epilogue, self.lib_exp,
                                 num_warps=4, enable_fp_fusion=False)
        else:
            merge_tiled[(24,)](partial, sums, prefixes, out, tiles, num_warps=4)
        return out
