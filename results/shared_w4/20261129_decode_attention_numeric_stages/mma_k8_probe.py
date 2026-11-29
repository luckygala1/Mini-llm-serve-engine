"""Verify SM120 paged Attention with the native BF16 MMA K=8 instruction."""
import argparse
import ctypes
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mini_llm.attention.fused_gather import FusedGatherAttention
from paged_mma import ordered_tile_sums, tiled_pv, tiled_qk
from preflight import capture, paired_timings
from score_recovery import single_key_lse
from stage_probe import (DIM, HEADS, KV_HEADS, LOG2E, PAGE, PAGES, TILE,
                         dense_inputs, errors, merge_instrumented, prepare)

LENGTHS = (127, 128, 129, 2047, 2048, 2049, 2177, 2304)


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
    ordered = ordered_tile_sums(scores + src, safe_prefix, row, True)
    tl.store(sums + (heads * TILES + tile)[:, None] * 4 + tl.arange(0, 4)[None, :],
             ordered, row[:, None] < 6)
    tl.store(prefixes + heads * TILES + tile, prefix, row < 6)


class PagedK8:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        ptr = ctypes.c_void_p
        number = ctypes.c_int
        self.library.launch_qk_k8.argtypes = [ptr, ptr, ptr, ptr, number, number, ptr, ptr, ptr]
        self.library.launch_qk_k8.restype = None
        self.library.launch_pv_k8.argtypes = [ptr, ptr, ptr, ptr, number, number, ptr, ptr]
        self.library.launch_pv_k8.restype = None

    def __call__(self, q, pools, meta, *, qk8=True, pv8=True, diagnostics=False):
        keys, values = pools
        pages = meta.block_table.shape[1]
        tiles = triton.cdiv(pages, 8)
        opts = dict(device=q.device, dtype=torch.float32)
        scores = torch.empty((HEADS, tiles, TILE), **opts)
        maxima = torch.empty((HEADS, tiles), **opts)
        tile_values = torch.empty((HEADS, tiles, DIM), **opts)
        sums = torch.empty((HEADS, tiles, 4), **opts)
        prefixes = torch.empty_like(maxima)
        out = torch.empty_like(q)
        lse = torch.empty(HEADS, **opts)
        stream = torch.cuda.current_stream().cuda_stream
        page_args = (meta.block_table.data_ptr(), meta.seq_lens.data_ptr(), pages, tiles)
        if qk8:
            self.library.launch_qk_k8(q.data_ptr(), keys.data_ptr(), *page_args,
                                      scores.data_ptr(), maxima.data_ptr(), stream)
        else:
            tiled_qk[(KV_HEADS, tiles)](
                q, keys, meta.block_table, meta.seq_lens, scores, maxima,
                q.stride(1), pages, tiles, DIM, num_warps=4,
            )
        if pv8:
            probs = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
            prepare_probs[(KV_HEADS, tiles)](
                scores, maxima, probs, sums, prefixes, tiles, triton.next_power_of_2(tiles),
                num_warps=4,
            )
            self.library.launch_pv_k8(probs.data_ptr(), values.data_ptr(), *page_args,
                                      tile_values.data_ptr(), stream)
        else:
            tiled_pv[(KV_HEADS, tiles)](
                values, meta.block_table, meta.seq_lens, scores, maxima, tile_values,
                sums, prefixes, pages, tiles, triton.next_power_of_2(tiles),
                True, True, TILE, num_warps=4,
            )
        merge_instrumented[(HEADS,)](
            tile_values, sums, prefixes, out, lse, tiles, num_warps=4, enable_fp_fusion=False,
        )
        return (out, scores) if diagnostics else out


@torch.inference_mode()
def run(library):
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    candidate = PagedK8(library)
    variants = {"k16_k16": (False, False), "k8_k16": (True, False),
                "k16_k8": (False, True), "k8_k8": (True, True)}
    cases = []
    for seed in (5090, 5091):
        q, pools, table = prepare(seed, "random")
        meta = SimpleNamespace(block_table=table, seq_lens=torch.empty(1, dtype=torch.int32, device="cuda"))
        for length in LENGTHS:
            meta.seq_lens.fill_(length)
            dense_k, _, _ = dense_inputs(*pools, meta, length)
            ordinary = single_key_lse(q, dense_k[:, :length])
            offset = -ordinary.to(torch.bfloat16)
            centered = single_key_lse(q, dense_k[:, :length], offset) - offset.float()
            anchor = (centered * LOG2E).reshape(HEADS, length)
            ref = FusedGatherAttention._split_value_sdpa(q, *pools, meta, PAGE * PAGES)
            measured = {}
            for name, (qk8, pv8) in variants.items():
                out, scores = candidate(q, pools, meta, qk8=qk8, pv8=pv8, diagnostics=True)
                measured[name] = dict(output=errors(ref, out), qk=errors(anchor, scores.flatten(1)[:, :length]))
            cases.append(dict(seed=seed, length=length, variants=measured))
            print("MMA_K8_COMPARE", seed, length,
                  {name: (row["qk"]["different"], row["output"]["different"])
                   for name, row in measured.items()}, flush=True)
    timings = None
    if all(case["variants"]["k8_k8"]["output"]["different"] == 0 for case in cases):
        q, pools, table = prepare(5095, "random")
        meta = SimpleNamespace(block_table=table, seq_lens=torch.full((1,), 2177, dtype=torch.int32, device="cuda"))
        calls = {"current": partial(FusedGatherAttention._split_value_sdpa, q, *pools, meta, PAGE * PAGES),
                 "k8_k8": partial(candidate, q, pools, meta)}
        graphs = {name: capture(fn) for name, fn in calls.items()}
        for length in (2048, 2049, 2177):
            meta.seq_lens.fill_(length)
            for graph, _ in graphs.values():
                graph.replay()
            assert torch.equal(graphs["current"][1], graphs["k8_k8"][1])
        timings = paired_timings({name: graph for name, (graph, _) in graphs.items()})
        print("MMA_K8_TIMING", {name: row["median_us"] for name, row in timings.items()}, flush=True)
    return dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cases=cases, graph_timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    report = run(args.library)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
