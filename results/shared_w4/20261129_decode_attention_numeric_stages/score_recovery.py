"""Use native single-key observations to replace only the QK stage."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import triton

from mini_llm.attention.fused_gather import FusedGatherAttention
from paged_mma import tiled_pv, tiled_qk
from stage_probe import (DIM, HEADS, KV_HEADS, LOG2E, PAGE, PAGES, QUERIES, TILE,
                         dense_inputs, errors, merge_instrumented, native, prepare)

LENGTHS = (128, 129, 1024, 2048, 2177)


def single_key_lse(q, k, offset=None):
    keys = k.shape[1]
    batch = KV_HEADS * keys
    q = q.view(KV_HEADS, QUERIES, 1, DIM).repeat_interleave(keys, dim=0)
    k = k.reshape(batch, 1, 1, DIM).contiguous()
    aligned = torch.zeros((batch, 1, QUERIES, 8), dtype=q.dtype, device=q.device)
    bias = aligned[..., :1]
    if offset is not None:
        bias.copy_(offset.transpose(1, 2).reshape(batch, 1, QUERIES, 1))
    _, lse, *_ = torch.ops.aten._efficient_attention_forward(
        q, k, k, bias, None, None, None, None, 0.0, 0, True,
    )
    return lse[:, 0, :QUERIES].contiguous().view(KV_HEADS, keys, QUERIES).transpose(1, 2)


def measure(q, pools, meta, length):
    keys, values = pools
    dense_k, dense_v, bias = dense_inputs(keys, values, meta, length)
    reference, ref_lse = native(q, dense_k, dense_v, bias)
    baseline = FusedGatherAttention._split_value_sdpa(q, keys, values, meta, PAGE * PAGES)
    assert torch.equal(reference, baseline)
    tiles = PAGES * PAGE // TILE
    fp32 = dict(dtype=torch.float32, device=q.device)
    tiled_scores = torch.empty((HEADS, tiles, TILE), **fp32)
    maxima = torch.empty((HEADS, tiles), **fp32)
    tiled_qk[(KV_HEADS, tiles)](
        q, keys, meta.block_table, meta.seq_lens, tiled_scores, maxima,
        q.stride(1), PAGES, tiles, DIM, num_warps=4,
    )

    # With one active key, the native LSE is (score + bias) after the
    # internal multiply/divide by log2(e). Centering shrinks that roundtrip.
    valid_k = dense_k[:, :length]
    plain = single_key_lse(q, valid_k)
    offset = -plain.to(torch.bfloat16)
    centered = single_key_lse(q, valid_k, offset) - offset.float()
    adjacent = torch.nextafter(offset, torch.full_like(offset, torch.inf))
    adjacent_centered = single_key_lse(q, valid_k, adjacent) - adjacent.float()
    scores = {"triton": tiled_scores}
    for name, finite in (("native_plain", plain), ("native_centered", centered),
                         ("native_centered_adjacent", adjacent_centered)):
        stored = torch.full_like(tiled_scores, -torch.inf)
        stored.flatten(1)[:, :length].copy_((finite * LOG2E).reshape(HEADS, length))
        scores[name] = stored

    partial = torch.empty((HEADS, tiles, DIM), **fp32)
    sums = torch.empty((HEADS, tiles, 4), **fp32)
    prefixes = torch.empty_like(maxima)
    lse = torch.empty((HEADS,), **fp32)
    out = torch.empty_like(q)
    return_report = dict(centered_vs_adjacent=errors(centered, adjacent_centered), variants={})
    anchor = scores["native_centered"].flatten(1)[:, :length]
    for name, candidate in scores.items():
        maxima.copy_(candidate.amax(dim=-1))
        tiled_pv[(KV_HEADS, tiles)](
            values, meta.block_table, meta.seq_lens, candidate, maxima,
            partial, sums, prefixes, PAGES, tiles, triton.next_power_of_2(tiles),
            True, True, TILE, num_warps=4,
        )
        merge_instrumented[(HEADS,)](
            partial, sums, prefixes, out, lse, tiles, num_warps=4, enable_fp_fusion=False,
        )
        return_report["variants"][name] = dict(
            output=errors(reference, out), lse=errors(ref_lse, lse),
            qk_vs_centered=errors(anchor, candidate.flatten(1)[:, :length]),
        )
    return return_report


@torch.inference_mode()
def run():
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    cases = []
    for seed in (5090, 5091):
        for mode in ("random", "exact_qk"):
            q, pools, table = prepare(seed, mode)
            meta = SimpleNamespace(block_table=table, seq_lens=torch.empty(1, dtype=torch.int32, device="cuda"))
            for length in LENGTHS:
                meta.seq_lens.fill_(length)
                row = measure(q, pools, meta, length)
                cases.append(dict(seed=seed, mode=mode, length=length, **row))
                print("SCORE_RECOVERY", seed, mode, length,
                      {name: data["output"]["different"] for name, data in row["variants"].items()},
                      flush=True)
    return dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cases=cases)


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
