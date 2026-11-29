"""Isolate BF16 paged Attention's ordered tile merge on live Decode inputs."""
from functools import partial

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from epilogue_probe import PagedK8, prepare_probs
from mini_llm.attention.fused_gather import FusedGatherAttention
from score_recovery import single_key_lse
from stage_probe import DIM, HEADS, KV_HEADS, LOG2E, PAGE, TILE, errors

# Earlier tile combine mode, final tile combine mode, exponential implementation.
MODES = {
    "post_norm": (True, 1, False),
    "match": (False, 0, False),
    "fused_carry_native_final": (True, 0, False),
    "fused_carry_native_final_fast_exp": (True, 0, True),
    "fused_carry_final_unfused": (True, 2, False),
    "fused_carry_final_fuse_source": (True, 3, False),
    "rounded_carry_post_norm": (False, 1, False),
    "rounded_carry_native_final_fast_exp": (False, 0, True),
}
PREFERRED = ("fused_carry_native_final", "match", "post_norm", *(
    name for name in MODES if name not in ("fused_carry_native_final", "match", "post_norm")
))


@triton.jit
def merge_tail(partial, sums, prefixes, out, TILES: tl.constexpr,
               FUSED_CARRY: tl.constexpr, FINAL: tl.constexpr, FAST_EXP: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, 256)
    maximum = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    value = tl.full((256,), 0.0, tl.float32)
    for i in range(TILES):
        row = head * TILES + i
        next_max = tl.load(prefixes + row)
        if FAST_EXP:
            change = tl.exp2(maximum - next_max)
        else:
            change = libdevice.exp2(maximum - next_max)
        scale = tl.where(next_max > maximum, change, 1.0)
        denom *= scale
        for warp in tl.static_range(4):
            denom += tl.load(sums + row * 4 + warp)
        new = tl.load(partial + row * 256 + d)
        if i == TILES - 1:
            inv = tl.div_rn(1.0, denom)
            if FINAL == 0:
                value = tl.fma(inv, new, (inv * scale) * value)
            elif FINAL == 1:
                if FUSED_CARRY:
                    value = tl.fma(scale, value, new) * inv
                else:
                    value = (scale * value + new) * inv
            elif FINAL == 2:
                value = inv * new + (inv * scale) * value
            else:
                value = tl.fma(inv * scale, value, inv * new)
        elif FUSED_CARRY:
            value = tl.fma(scale, value, new)
        else:
            value = scale * value + new
        maximum = next_max
    tl.store(out + head * 256 + d, value)


class TailAttention(FusedGatherAttention):
    def __init__(self, library):
        super().__init__(compact_kv=True, varlen_kv=True, split_attention_v=True)
        self.ops = PagedK8(library)
        self.layers = {}
        self.record = False
        self.split = False
        self.mode = "post_norm"
        self.mask = None
        self.target_length = None

    def _decode_attention(self, q, k, v, layer, meta, cache):
        output = super()._decode_attention(q, k, v, layer, meta, cache)
        if self.record:
            self.layers[layer] = (q, k, v, meta, cache, output)
        return output

    def _split_value_sdpa(self, q, keys, values, meta, tokens):
        native = partial(super()._split_value_sdpa, q, keys, values, meta, tokens)
        if not self.split:
            return native()
        output = self.evaluate(q, keys, values, meta, (self.mode,))[0][self.mode]
        if self.mask is None:
            return output
        if self.mask == "before":
            use_k8 = meta.seq_lens[0] < self.target_length
        else:
            assert self.mask == "at"
            use_k8 = meta.seq_lens[0] == self.target_length
        return torch.where(use_k8, output, native())

    def evaluate(self, q, keys, values, meta, variants):
        assert all(t.dtype == torch.bfloat16 and t.is_cuda for t in (q, keys, values))
        assert q.shape == (1, HEADS, DIM) and keys.shape == values.shape
        assert keys.shape[1:] == (PAGE, KV_HEADS, DIM)
        assert keys.is_contiguous() and values.is_contiguous()
        assert meta.block_table.dtype == meta.seq_lens.dtype == torch.int32
        assert meta.block_table.is_contiguous()
        q = q.contiguous()
        pages = meta.block_table.shape[1]
        tiles = triton.cdiv(pages, TILE // PAGE)
        args = (meta.block_table.data_ptr(), meta.seq_lens.data_ptr(), pages, tiles)
        opts = dict(device=q.device, dtype=torch.float32)
        scores = torch.empty((HEADS, tiles, TILE), **opts)
        maxima = torch.empty((HEADS, tiles), **opts)
        weights = torch.empty(scores.shape, dtype=q.dtype, device=q.device)
        parts = torch.empty((HEADS, tiles, DIM), **opts)
        sums = torch.empty((HEADS, tiles, 4), **opts)
        prefixes = torch.empty_like(maxima)
        stream = torch.cuda.current_stream().cuda_stream
        self.ops.library.launch_qk_k8(q.data_ptr(), keys.data_ptr(), *args, scores.data_ptr(),
                                      maxima.data_ptr(), stream)
        result = {}
        for fast in dict.fromkeys(MODES[name][2] for name in variants):
            prepare_probs[(KV_HEADS, tiles)](
                scores, maxima, weights, sums, prefixes, tiles, triton.next_power_of_2(tiles),
                fast, num_warps=4,
            )
            self.ops.library.launch_pv_k8(weights.data_ptr(), values.data_ptr(), *args, parts.data_ptr(), stream)
            for name in variants:
                carry, last, exp = MODES[name]
                if exp == fast:
                    out = torch.empty_like(q)
                    merge_tail[(HEADS,)](parts, sums, prefixes, out, tiles, carry, last, exp,
                                         num_warps=4, enable_fp_fusion=False)
                    result[name] = out
        return result, scores


def native_qk_comparison(q, keys, scores, meta, length):
    ids = meta.block_table[0, :triton.cdiv(length, PAGE)].long()
    assert bool((ids >= 0).all())
    dense = keys.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).contiguous()
    plain = single_key_lse(q.contiguous(), dense)
    offset = -plain.to(torch.bfloat16)
    anchor = (single_key_lse(q.contiguous(), dense, offset) - offset.float()) * LOG2E
    return errors(anchor.reshape(HEADS, length), scores.flatten(1)[:, :length])


def isolate_value_tiles(attention, q, keys, values, meta, length):
    tokens = meta.block_table.shape[1] * PAGE
    table = meta.block_table[0]
    tile_pages = TILE // PAGE
    scratch = torch.zeros_like(values)
    rows = []
    for tile in range(triton.cdiv(length, TILE)):
        start, end = tile * tile_pages, min((tile + 1) * tile_pages, triton.cdiv(length, PAGE))
        pages = table[start:end].long()
        assert bool((pages >= 0).all())
        scratch.zero_()
        scratch.index_copy_(0, pages, values.index_select(0, pages))
        baseline = FusedGatherAttention._split_value_sdpa(q, keys, scratch, meta, tokens)
        outputs, _ = attention.evaluate(q, keys, scratch, meta, MODES)
        rows.append(dict(tile=tile, variants={name: errors(baseline, out) for name, out in outputs.items()}))
    return rows
