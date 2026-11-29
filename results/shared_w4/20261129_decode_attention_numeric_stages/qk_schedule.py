"""Compare parallel BF16 dot layouts to the recovered native scores."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from paged_mma import page_offsets, tiled_qk, tiled_pv
from score_recovery import single_key_lse
from stage_probe import (DIM, HEADS, KV_HEADS, LOG2E, PAGE, PAGES, QUERIES, TILE,
                         dense_inputs, errors, merge_instrumented, native, prepare)

LENGTHS = (128, 1024, 2048, 2177)


@triton.jit
def qk_layout(query, keys, table, length, scores,
              PAGES: tl.constexpr, TILES: tl.constexpr, ROWS: tl.constexpr,
              TRANSPOSED: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    row = tl.arange(0, ROWS)
    token = tl.arange(0, 128)
    d = tl.arange(0, 256)
    h = head * 6 + row
    offset, valid = page_offsets(table, length, tile, token, d, head, PAGES)
    q = tl.load(query + h[:, None] * 256 + d[None, :], row[:, None] < 6, other=0)
    k = tl.load(keys + offset, valid[:, None], other=0)
    if TRANSPOSED:
        score = tl.trans(tl.dot(k, tl.trans(q)))
    else:
        score = tl.dot(q, tl.trans(k))
    score = tl.where(valid[None, :], score * (1.4426950408889634 / 16.0), -float("inf"))
    out_row = h * TILES + tile
    tl.store(scores + out_row[:, None] * 128 + token[None, :], score, row[:, None] < 6)


def trace_summary(kernel):
    ptx = kernel.asm["ptx"]
    ttgir = kernel.asm["ttgir"]
    instructions = re.findall(r"\b(?:mma\.sync|wgmma|tcgen05)[\w.]+", ptx)
    layouts = re.findall(r"#ttg\.nvidia_mma<[^>]+>", ttgir)
    return dict(mma_operations=dict(Counter(instructions)), layouts=layouts,
                targets=re.findall(r"\.target [^\n]+", ptx))


def score_report(q, pools, meta, length):
    keys, values = pools
    dense_k, dense_v, bias = dense_inputs(keys, values, meta, length)
    ref, ref_lse = native(q, dense_k, dense_v, bias)
    plain = single_key_lse(q, dense_k[:, :length])
    offset = -plain.to(torch.bfloat16)
    centered_scores = (single_key_lse(q, dense_k[:, :length], offset) - offset.float()) * LOG2E
    anchor = centered_scores.reshape(HEADS, length)
    tiles = PAGES * PAGE // TILE
    opts = dict(dtype=torch.float32, device=q.device)
    current = torch.empty((HEADS, tiles, TILE), **opts)
    maxima = torch.empty((HEADS, tiles), **opts)
    compiled = tiled_qk[(KV_HEADS, tiles)](
        q, keys, meta.block_table, meta.seq_lens, current, maxima,
        q.stride(1), PAGES, tiles, DIM, num_warps=4,
    )
    variants = {"triton_current": current}
    trace = {"triton_current": trace_summary(compiled)}
    for name, rows, transpose in (("triton_q32", 32, False), ("triton_transpose", 16, True),
                                   ("triton_q32_transpose", 32, True)):
        candidate = torch.empty_like(current)
        compiled = qk_layout[(KV_HEADS, tiles)](
            q, keys, meta.block_table, meta.seq_lens, candidate,
            PAGES, tiles, rows, transpose, num_warps=4,
        )
        trace[name] = trace_summary(compiled)
        variants[name] = candidate

    q_pad = torch.nn.functional.pad(q.view(KV_HEADS, QUERIES, DIM), (0, 0, 0, 32 - QUERIES))
    q_batch = q_pad[:, None].expand(-1, tiles, -1, -1).reshape(KV_HEADS * tiles, 32, DIM)
    k_batch = dense_k.view(KV_HEADS * tiles, TILE, DIM)
    bmm = torch.bmm(q_batch, k_batch.transpose(1, 2), out_dtype=torch.float32)
    bmm = bmm.view(KV_HEADS, tiles, 32, TILE)[:, :, :QUERIES].transpose(1, 2)
    bmm = (bmm * (LOG2E / 16)).reshape_as(current).contiguous()
    bmm.flatten(1)[:, length:] = -torch.inf
    variants["cublas_bf16_float32"] = bmm

    anchor_full = torch.full_like(current, -torch.inf)
    anchor_full.flatten(1)[:, :length].copy_(anchor)
    variants["native_centered"] = anchor_full
    partial = torch.empty((HEADS, tiles, DIM), **opts)
    sums = torch.empty((HEADS, tiles, 4), **opts)
    prefixes = torch.empty_like(maxima)
    lse = torch.empty(HEADS, **opts)
    output = torch.empty_like(q)
    report = {}
    for name, candidate in variants.items():
        maxima.copy_(candidate.amax(dim=-1))
        tiled_pv[(KV_HEADS, tiles)](
            values, meta.block_table, meta.seq_lens, candidate, maxima, partial, sums, prefixes,
            PAGES, tiles, triton.next_power_of_2(tiles), True, True, TILE, num_warps=4,
        )
        merge_instrumented[(HEADS,)](
            partial, sums, prefixes, output, lse, tiles, num_warps=4, enable_fp_fusion=False,
        )
        report[name] = dict(qk=errors(anchor, candidate.flatten(1)[:, :length]),
                            output=errors(ref, output), lse=errors(ref_lse, lse))
    return report, trace


@torch.inference_mode()
def run():
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    cases = []
    trace = None
    for seed in (5090, 5091):
        q, pools, table = prepare(seed, "random")
        meta = SimpleNamespace(block_table=table, seq_lens=torch.empty(1, dtype=torch.int32, device="cuda"))
        for length in LENGTHS:
            meta.seq_lens.fill_(length)
            stats, instructions = score_report(q, pools, meta, length)
            if trace is not None:
                assert trace == instructions
            trace = instructions
            cases.append(dict(seed=seed, length=length, variants=stats))
            print("QK_SCHEDULE", seed, length,
                  {name: (item["qk"]["different"], item["output"]["different"]) for name, item in stats.items()},
                  flush=True)
    return dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                instructions=trace, cases=cases)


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
