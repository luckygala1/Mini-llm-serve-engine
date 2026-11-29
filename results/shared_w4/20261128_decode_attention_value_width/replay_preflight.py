"""Run one V split through changed paged KV and fixed-address CUDA Graph Replay."""
import argparse
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheConfig, KVCacheManager
from value_width import native_value_width


BLOCK_SIZE = 16
GRAPH_PAGES = 144
PHYSICAL_PAGES = 192
LENGTHS = (2047, 2048, 2049, 2176, 2241)


def make_cache():
    return KVCacheManager(KVCacheConfig(
        num_layers=1, num_blocks=PHYSICAL_PAGES, block_size=BLOCK_SIZE, num_kv_heads=4,
        head_dim=256, dtype=torch.bfloat16, device="cuda",
    ), BlockManager(PHYSICAL_PAGES, BLOCK_SIZE, enable_prefix_cache=False))


def prime(length, seed, metadata, qkv, cache, reference):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    blocks = ceil(length / BLOCK_SIZE)
    physical = torch.randperm(PHYSICAL_PAGES, device="cuda", generator=generator)[:blocks]
    metadata.block_table.fill_(-1)
    metadata.block_table[0, :blocks].copy_(physical)
    metadata.seq_lens.fill_(length)
    metadata.slot_mapping.copy_(physical[-1:] * BLOCK_SIZE + (length - 1) % BLOCK_SIZE)
    for tensor in qkv:
        tensor.copy_(torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device,
                                 generator=generator))
    for live, control in ((cache.k_cache[0], reference.k_cache[0]),
                          (cache.v_cache[0], reference.v_cache[0])):
        live.fill_(float("nan"))
        history = torch.randn((blocks, BLOCK_SIZE, 4, 256), dtype=live.dtype,
                              device=live.device, generator=generator)
        live.index_copy_(0, physical, history)
        control.copy_(live)


@torch.inference_mode()
def run(splits):
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    qkv = tuple(torch.empty((1, heads, 256), **kwargs) for heads in (24, 4, 4))
    metadata = SimpleNamespace(
        block_table=torch.empty((1, GRAPH_PAGES), dtype=torch.int32, device="cuda"),
        seq_lens=torch.empty((1,), dtype=torch.int32, device="cuda"),
        slot_mapping=torch.empty((1,), dtype=torch.long, device="cuda"),
    )
    cache, ref = make_cache(), make_cache()
    reference = FusedGatherAttention(compact_kv=True)
    prime(LENGTHS[0], 5090, metadata, qkv, cache, ref)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            native_value_width(*qkv, 0, metadata, cache, value_splits=splits)
    torch.cuda.current_stream().wait_stream(side)
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        output = native_value_width(*qkv, 0, metadata, cache, value_splits=splits)
    pointer = output.data_ptr()
    snapshots = []
    previous = None
    for i, length in enumerate(LENGTHS):
        prime(length, 5100 + i, metadata, qkv, cache, ref)
        cuda_graph.replay()
        expected = reference._decode_attention(*qkv, 0, metadata, ref)
        assert output.dtype == expected.dtype == torch.bfloat16
        assert output.shape == expected.shape == (1, 24, 256)
        assert output.data_ptr() == pointer and torch.isfinite(output).all()
        assert previous is None or not torch.equal(previous, output)
        previous = output.clone()
        for pool, expected_value in zip(cache.get_layer_cache(0), qkv[1:], strict=True):
            observed = pool.flatten(0, 1).index_select(0, metadata.slot_mapping)
            assert torch.equal(observed.view(torch.int16), expected_value.view(torch.int16))
        changed = int(torch.count_nonzero(output.view(torch.int16) != expected.view(torch.int16)))
        snapshots.append(dict(length=length, bitwise_equal_count=output.numel()-changed,
                              element_count=output.numel(), replay_address_stable=True))
    if splits == 1:
        assert all(s["bitwise_equal_count"] == s["element_count"] for s in snapshots)
    return dict(value_splits=splits, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), capture=True, replays=snapshots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--value-splits", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = run(args.value_splits)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
