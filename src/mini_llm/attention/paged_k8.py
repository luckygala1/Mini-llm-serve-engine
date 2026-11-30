"""Direct-paged BF16 single-request Attention with fixed K8 MMA tiles."""
import importlib

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def ordered_tile_sums(score_ptr, prefix, qrow):
    # Four column warps per 128-key tile. Each quad distributes pairs of
    # the eight m16n8 columns across four lanes, then shuffles XOR 1 and 2.
    lane = tl.arange(0, 16)
    column = 32 * (lane // 4) + 2 * (lane % 4)
    serial = tl.full((16, 16), 0.0, tl.float32)
    for offset in tl.static_range(0, 32, 8):
        for j in tl.static_range(2):
            score = tl.load(score_ptr[:, None] + (column + offset + j)[None, :],
                            qrow[:, None] < 6, other=-float("inf"))
            serial += libdevice.exp2(score - prefix[:, None])
    even, odd = tl.split(tl.reshape(serial, (16, 4, 2, 2)))
    pair_left, pair_right = tl.split(even + odd)
    return pair_left + pair_right


@triton.jit
def prepare_probs(scores, maxima, probs, sums, prefixes, TILES: tl.constexpr,
                  TPAD: tl.constexpr):
    kv, tile = tl.program_id(0), tl.program_id(1)
    row = tl.arange(0, 16)
    heads = kv * 6 + row
    previous = tl.arange(0, TPAD)
    prefix = tl.max(tl.load(maxima + heads[:, None] * TILES + previous[None, :],
                           (row[:, None] < 6) & (previous[None, :] <= tile),
                           other=-float("inf")), 1)
    safe_prefix = tl.where(prefix == -float("inf"), 0.0, prefix)
    src = (heads * TILES + tile) * 128
    indices = src[:, None] + tl.arange(0, 128)[None, :]
    score = tl.load(scores + indices, row[:, None] < 6, other=-float("inf"))
    weights = libdevice.exp2(score - safe_prefix[:, None])
    tl.store(probs + indices, weights, row[:, None] < 6)
    ordered = ordered_tile_sums(scores + src, safe_prefix, row)
    tl.store(sums + (heads * TILES + tile)[:, None] * 4 + tl.arange(0, 4)[None, :],
             ordered, row[:, None] < 6)
    tl.store(prefixes + heads * TILES + tile, prefix, row < 6)


@triton.jit
def _rounded_gate(value, gate):
    # The existing output gate consumes BF16 Attention and rounds sigmoid
    # to BF16 before multiplication.
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate.to(tl.float32)))
    return value.to(tl.bfloat16).to(tl.float32) * sigmoid.to(tl.bfloat16).to(tl.float32)


@triton.jit
def merge_tiles(partial, sums, prefixes, out, TILES: tl.constexpr, gate=None):
    head = tl.program_id(0)
    column = tl.arange(0, 256)
    maximum = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    value = tl.full((256,), 0.0, tl.float32)
    for i in range(TILES):
        row = head * TILES + i
        new_max = tl.load(prefixes + row)
        scale = tl.where(new_max > maximum, libdevice.exp2(maximum - new_max), 1.0)
        denom *= scale
        for warp in tl.static_range(4):
            denom += tl.load(sums + row * 4 + warp)
        new = tl.load(partial + row * 256 + column)
        if i == TILES - 1:
            inverse = tl.div_rn(1.0, tl.where(denom == 0, 1.0, denom))
            value = tl.fma(inverse, new, (inverse * scale) * value)
        else:
            value = tl.fma(scale, value, new)
        maximum = new_max
    index = head * 256 + column
    if gate is not None:
        value = _rounded_gate(value, tl.load(gate + index))
    tl.store(out + index, value)


def load_paged_k8():
    try:
        ops = importlib.import_module("mini_llm.ops._paged_attention_k8")
    except ImportError as exc:
        raise RuntimeError("Build the optional K8 Attention extension with setup_int4.py --paged-k8-only") from exc

    def decode(q, keys, values, meta, *, gate=None):
        q = q.contiguous()
        if gate is not None and (gate.shape != q.shape or gate.dtype != torch.bfloat16
                                 or gate.device != q.device or not gate.is_contiguous()):
            raise ValueError("Paged K8 output gating requires a contiguous BF16 tensor in query-head layout")
        tiles = triton.cdiv(meta.block_table.shape[1], 8)
        fp32 = dict(device=q.device, dtype=torch.float32)
        scores = torch.empty((24, tiles, 128), **fp32)
        maxima = torch.empty((24, tiles), **fp32)
        probs = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
        partial = torch.empty((24, tiles, 256), **fp32)
        sums = torch.empty((24, tiles, 4), **fp32)
        prefixes = torch.empty_like(maxima)
        out = torch.empty_like(q)
        ops.launch_qk(q, keys, meta.block_table, meta.seq_lens, scores, maxima)
        prepare_probs[(4, tiles)](scores, maxima, probs, sums, prefixes, tiles,
                                  triton.next_power_of_2(tiles), num_warps=4)
        ops.launch_pv(probs, values, meta.block_table, meta.seq_lens, partial)
        merge_tiles[(24,)](partial, sums, prefixes, out, tiles, gate, num_warps=4, enable_fp_fusion=False)
        return out

    return decode
