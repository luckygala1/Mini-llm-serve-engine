"""Locate BF16 Attention differences with fixed logical KV and controlled inputs."""
import argparse
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mini_llm.attention.fused_gather import FusedGatherAttention
from paged_mma import tiled_qk, tiled_pv

HEADS, KV_HEADS, QUERIES, DIM = 24, 4, 6, 256
PAGE, TILE, PAGES, PHYSICAL_PAGES = 16, 128, 144, 192
LENGTHS = (127, 128, 129, 255, 256, 1024, 2047, 2048, 2049, 2177)
MODES = ("random", "uniform_qk", "single_tile_value", "exact_qk")
LOG2E = 1.4426950408889634


@triton.jit
def merge_instrumented(partial, sums, prefixes, result, lse,
                       TILES: tl.constexpr):
    head = tl.program_id(0)
    column = tl.arange(0, 256)
    base = head * TILES
    max_score = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    accum = tl.full((256,), 0.0, tl.float32)
    for i in range(TILES):
        score = tl.load(prefixes + base + i)
        keep = tl.where(score == max_score, 1.0, libdevice.exp2(max_score - score))
        denom *= keep
        for warp in tl.static_range(4):
            denom += tl.load(sums + 4 * (base + i) + warp)
        term = tl.load(partial + (base + i) * 256 + column)
        alpha = 1.0
        if i == TILES - 1:
            alpha = tl.div_rn(1.0, denom)
        accum = tl.fma(alpha, term, alpha * keep * accum)
        max_score = score
    tl.store(result + head * 256 + column, accum)
    tl.store(lse + head, tl.div_rn(max_score, 1.4426950408889634) + tl.log(denom))



@triton.jit
def materialize_weights(scores, prefixes, result, ROWS: tl.constexpr):
    row = tl.program_id(0)
    token = tl.arange(0, 128)
    score = tl.load(scores + row * 128 + token, row < ROWS)
    prefix = tl.load(prefixes + row, row < ROWS)
    weights = libdevice.exp2(score - prefix)
    tl.store(result + row * 128 + token, weights, row < ROWS)


def dense_inputs(keys, values, meta, length):
    idx = meta.block_table[0].long()
    valid = torch.arange(PAGES * PAGE, device=keys.device) < length
    bias = torch.zeros((1, 1, 1, PAGES * PAGE), dtype=keys.dtype, device=keys.device)
    bias[..., ~valid] = -torch.inf
    tensors = []
    for pool in (keys, values):
        dense = pool.index_select(0, idx).flatten(0, 1).transpose(0, 1).contiguous()
        dense[:, ~valid] = 0
        tensors.append(dense)
    return *tensors, bias


def native(q, k, v, bias):
    total = k.shape[1]
    query = q.reshape(KV_HEADS, QUERIES, 1, DIM).expand(-1, -1, 4, -1)
    k = k.unsqueeze(2).expand(-1, -1, 4, -1)
    v = v.view(KV_HEADS, total, 4, DIM // 4)
    bias = bias.expand(KV_HEADS, 4, QUERIES, total)
    output, lse, *_ = torch.ops.aten._efficient_attention_forward(
        query, k, v, bias, None, None, None, None, 0.0, 0, True,
    )
    valid = lse[:, :, :QUERIES]
    assert torch.equal(valid, valid[:, :1].expand_as(valid))
    return output.view_as(q), valid[:, 0].flatten()


def native_single_scores(q, dense_k, starts):
    # One valid key makes the native LSE report that key's score in natural-log units.
    k = dense_k.index_select(1, starts).reshape(-1, 1, 1, DIM).contiguous()
    query = q.view(KV_HEADS, QUERIES, 1, DIM).repeat_interleave(starts.numel(), dim=0)
    aligned = torch.zeros((k.shape[0], 1, 1, 8), dtype=q.dtype, device=q.device)
    bias = aligned[..., :1].expand(-1, 1, QUERIES, 1)
    _, lse, *_ = torch.ops.aten._efficient_attention_forward(
        query, k, k, bias, None, None, None, None, 0.0, 0, True,
    )
    return lse[:, 0, :QUERIES].view(KV_HEADS, starts.numel(), QUERIES).transpose(1, 2)


def errors(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = (a.float() - b.float()).abs()
    integer = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return dict(different=int((a.view(integer) != b.view(integer)).count_nonzero()),
                values=a.numel(), max_abs=float(delta.max()),
                rms=float(delta.square().mean().sqrt()))


def prepare(seed, mode):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kw = dict(dtype=torch.bfloat16, device="cuda", generator=g)
    q = torch.randn((1, HEADS, DIM), **kw)
    distinct_pages = torch.randperm(PHYSICAL_PAGES, device=q.device, generator=g)[:PAGES]
    pools = [torch.full((PHYSICAL_PAGES, PAGE, KV_HEADS, DIM), float("nan"),
                        dtype=q.dtype, device=q.device) for _ in range(2)]
    key, value = [torch.randn((PAGES, PAGE, KV_HEADS, DIM), **kw) for _ in pools]
    if mode == "uniform_qk":
        q.zero_()
    elif mode == "single_tile_value":
        value.zero_()
        value.view(-1, KV_HEADS, DIM)[:TILE].copy_(
            torch.eye(TILE, DIM, dtype=q.dtype, device=q.device)[:, None, :]
        )
    elif mode == "exact_qk":
        # A single product +/-16 is exactly representable; scale=1/16.
        q.zero_()
        q[..., 0] = 16.0
        key.zero_()
        key[..., 0] = torch.randint(-1, 2, key.shape[:-1], device=q.device, generator=g)
    for pool, rows in zip(pools, (key, value), strict=True):
        pool.index_copy_(0, distinct_pages, rows)
    return q, pools, distinct_pages.to(torch.int32).view(1, PAGES)


def compute(q, pools, meta, length):
    keys, values = pools
    dense_k, dense_v, bias = dense_inputs(keys, values, meta, length)
    ref, ref_lse = native(q, dense_k, dense_v, bias)
    # Ensure instrumentation preserved the production output before comparing.
    baseline = FusedGatherAttention._split_value_sdpa(q, keys, values, meta, PAGE * PAGES)
    assert torch.equal(ref.view(torch.int16), baseline.view(torch.int16))

    tiles = ceil(PAGES * PAGE / TILE)
    fp32 = dict(dtype=torch.float32, device=q.device)
    scores = torch.empty((HEADS, tiles, TILE), **fp32)
    maxima = torch.empty((HEADS, tiles), **fp32)
    partial = torch.empty((HEADS, tiles, DIM), **fp32)
    sums = torch.empty((HEADS, tiles, 4), **fp32)
    prefixes = torch.empty_like(maxima)
    lse = torch.empty((HEADS,), **fp32)
    weights = torch.empty(scores.shape, dtype=q.dtype, device=q.device)
    result = torch.empty_like(q)
    tiled_qk[(KV_HEADS, tiles)](
        q, keys, meta.block_table, meta.seq_lens, scores, maxima,
        q.stride(1), PAGES, tiles, DIM, num_warps=4,
    )
    q_grouped = q.reshape(KV_HEADS, QUERIES, DIM)
    fp64_scores = (q_grouped.double() @ dense_k.double().transpose(1, 2)).float()
    fp64_scores = (fp64_scores * (LOG2E / 16.0)).reshape_as(scores)
    fp64_scores.reshape(HEADS, -1)[:, length:] = -torch.inf
    compared = dict(
        qk_vs_fp64=errors(scores.flatten(1)[:, :length], fp64_scores.flatten(1)[:, :length]),
    )
    starts = torch.arange(0, length, max(1, length // 64), device=q.device)
    native_individual = native_single_scores(q, dense_k, starts)
    for name, candidate_scores in (("tensor_core", scores), ("fp64", fp64_scores)):
        selected = candidate_scores.flatten(1).index_select(1, starts)
        comparison = errors(native_individual, selected.view(KV_HEADS, QUERIES, -1) / LOG2E)
        compared["single_key_" + name] = comparison

    for score_name, selected_scores in (("triton_qk", scores), ("fp64_qk", fp64_scores)):
        maxima.copy_(selected_scores.amax(dim=-1))
        tiled_pv[(KV_HEADS, tiles)](
            values, meta.block_table, meta.seq_lens, selected_scores, maxima,
            partial, sums, prefixes, PAGES, tiles, triton.next_power_of_2(tiles),
            True, True, TILE, num_warps=4,
        )
        materialize_weights[(HEADS * tiles,)](
            selected_scores, prefixes, weights, HEADS * tiles, num_warps=4,
        )
        v_tiles = dense_v.reshape(KV_HEADS, tiles, TILE, DIM).double()
        weight_rows = weights.reshape(KV_HEADS, QUERIES, tiles, TILE).transpose(1, 2).double()
        fp64_partial = (weight_rows @ v_tiles).float().transpose(1, 2).reshape_as(partial).contiguous()
        compared[score_name + "_pv_vs_fp64"] = errors(partial, fp64_partial)
        for pv_name, selected_partial in (("triton_pv", partial), ("fp64_pv", fp64_partial)):
            merge_instrumented[(HEADS,)](
                selected_partial, sums, prefixes, result, lse, tiles,
                num_warps=4, enable_fp_fusion=False,
            )
            name = score_name + "_" + pv_name
            compared[name] = dict(output=errors(ref, result), lse=errors(ref_lse, lse))
    return compared


@torch.inference_mode()
def run():
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    cases = []
    for seed in (5090, 5091):
        for mode in MODES:
            q, pools, table = prepare(seed, mode)
            length_tensor = torch.empty(1, dtype=torch.int32, device="cuda")
            meta = SimpleNamespace(block_table=table, seq_lens=length_tensor)
            for length in LENGTHS:
                length_tensor.fill_(length)
                record = compute(q, pools, meta, length)
                cases.append(dict(seed=seed, input_mode=mode, length=length, measurements=record))
                print("STAGE", seed, mode, length,
                      [record[name]["output"]["different"] for name in
                       ("triton_qk_triton_pv", "fp64_qk_triton_pv", "triton_qk_fp64_pv", "fp64_qk_fp64_pv")],
                      flush=True)
    return dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                lengths=LENGTHS, modes=MODES, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    report = run()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
