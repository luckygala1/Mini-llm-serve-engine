"""Verify direct KV writes through real physical pages and time the removed launches."""

import argparse
from functools import partial
import json
from math import ceil
from pathlib import Path
from statistics import median

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.attention.metadata import AttentionMetadata
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheConfig, KVCacheManager
from mini_llm.ops.attention_decode_prepare import prepare


PAGE, KV_HEADS, DIM, POOL_BLOCKS = 16, 4, 256, 149


def metadata(bucket_blocks, device="cuda"):
    ints = dict(device=device, dtype=torch.int32)
    return AttentionMetadata(
        seq_ids=[0], query_start_loc=torch.tensor([0, 1], **ints),
        seq_lens=torch.ones(1, **ints), context_lens=torch.zeros(1, **ints),
        block_table=torch.full((1, bucket_blocks), -1, **ints),
        slot_mapping=torch.zeros(1, dtype=torch.long, device=device),
        positions=torch.zeros(1, dtype=torch.long, device=device), is_prefill=[False],
    )


def stage(meta, length):
    blocks = ceil(length / PAGE)
    physical = [(i * 17 + 9) % POOL_BLOCKS for i in range(blocks)]
    meta.block_table.fill_(-1)
    meta.block_table[0, :blocks].copy_(torch.tensor(physical, dtype=torch.int32))
    meta.seq_lens.fill_(length)
    meta.context_lens.fill_(length - 1)
    meta.positions.fill_(length - 1)
    slot = physical[-1] * PAGE + (length - 1) % PAGE
    meta.slot_mapping.fill_(slot)
    return slot


def cache(layers):
    cfg = KVCacheConfig(layers, POOL_BLOCKS, PAGE, KV_HEADS, DIM, torch.bfloat16, "cuda")
    kv = KVCacheManager(cfg, BlockManager(POOL_BLOCKS, PAGE))
    kv.k_cache.fill_(0.125)
    kv.v_cache.fill_(-0.125)
    return kv


def rng_inputs(rng, layer_count):
    y = torch.randn((layer_count, 14336), device="cuda", generator=rng)
    bf16 = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    weights_q = torch.randn((layer_count, DIM), **bf16) / 8
    weights_k = torch.randn((layer_count, DIM), **bf16) / 8
    theta = torch.rand((64,), **bf16)
    return y, weights_q, weights_k, theta.cos(), theta.sin()


def prepare_and_store(inputs, cache, meta, layer, candidate):
    y, wq, wk, cos, sin = inputs
    keys, values = cache.get_layer_cache(layer)
    buffers = (keys, values, meta.slot_mapping) if candidate else None
    q, k, v, gate = prepare(y[layer], wq[layer], wk[layer], cos, sin, 1e-6,
                            ordered_stats=True, paged_kv=buffers)
    if not candidate:
        cache.write(layer, k, v, meta.slot_mapping)
    return q, gate


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def correctness(rng, bucket, lengths):
    backend = FusedGatherAttention(compact_kv=True, varlen_kv=True, paged_k8=True)
    inputs = rng_inputs(rng, 1)
    meta = metadata(bucket)
    arm_cache = [cache(1), cache(1)]
    stage(meta, 1)

    def forward(i):
        keys, values = arm_cache[i].get_layer_cache(0)
        if i == 0:
            y, wq, wk, cos, sin = inputs
            q, k, v, gate = prepare(y[0], wq[0], wk[0], cos, sin, 1e-6, ordered_stats=True)
            attention = backend.forward(q, k, v, 0, meta, arm_cache[i])
        else:
            q, gate = prepare_and_store(inputs, arm_cache[i], meta, 0, True)
            attention = backend.attend_written_kv(q, keys, values, meta)
        return q, gate, attention, attention.reshape(1, -1) * torch.sigmoid(gate.reshape(1, -1))

    arms = [capture(partial(forward, i)) for i in range(2)]
    results = []
    for length in lengths:
        slot = stage(meta, length)
        new, _, _, cos, sin = rng_inputs(rng, 1)
        inputs[0].copy_(new)
        inputs[-2].copy_(cos)
        inputs[-1].copy_(sin)
        for graph, _ in arms:
            graph.replay()
        labels = ("q", "gate", "attention", "gated_attention")
        exact = {label: torch.equal(a, b) for label, a, b in zip(labels, arms[0][1], arms[1][1], strict=True)}
        assert all(torch.isfinite(x).all() for _, tensors in arms for x in tensors)
        for name in ("k_cache", "v_cache"):
            before = getattr(arm_cache[0], name)
            after = getattr(arm_cache[1], name)
            exact[name] = torch.equal(before, after)
            slot_value = after.view(-1, KV_HEADS, DIM)[slot]
            assert not torch.all(slot_value == (0.125 if name == "k_cache" else -0.125))
        results.append(dict(length=length, slot=slot, exact=exact))
    return dict(bucket_tokens=bucket * PAGE, per_replay=results,
                exact=all(all(row["exact"].values()) for row in results))


def timings(rng):
    meta = metadata(8)
    stage(meta, 120)
    inputs = rng_inputs(rng, 16)
    stores = [cache(16), cache(16)]

    def run_arm(index):
        return tuple(prepare_and_store(inputs, stores[index], meta, layer, bool(index)) for layer in range(16))

    captured = [capture(partial(run_arm, arm)) for arm in range(2)]
    pairs_us = []
    for pair in range(6):
        row = {}
        for arm in ((0, 1) if pair % 2 == 0 else (1, 0)):
            graph, _ = captured[arm]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(64):
                graph.replay()
            end.record()
            end.synchronize()
            row["candidate" if arm else "control"] = start.elapsed_time(end) * 1000 / 64
        pairs_us.append(row)
    changes = [1 - pair["candidate"] / pair["control"] for pair in pairs_us]
    return dict(pairs_us=pairs_us, median_drop=median(changes), candidate_faster=sum(x > 0 for x in changes))


@torch.inference_mode()
def main(output):
    assert torch.cuda.get_device_capability() == (12, 0)
    rng = torch.Generator(device="cuda").manual_seed(20261130)
    rows = [
        correctness(rng, 8, (16, 17, 32, 33, 64, 65, 127, 128)),
        correctness(rng, 130, (16, 17, 32, 33, 2032, 2033, 2048, 2065)),
    ]
    performance = timings(rng) if all(c["exact"] for c in rows) else None
    eligible = performance is not None and performance["candidate_faster"] >= 5 and performance["median_drop"] > 0
    output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                      correctness=rows, performance=performance, eligible=eligible),
                                 indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    main(args.output)
