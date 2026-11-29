"""CUDA Graph replay checks and paired timings for native Attention layouts."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from parallel_attention import VARIANTS, candidate_decode
from replay_preflight import GRAPH_PAGES, make_cache, prime

LENGTHS = (2047, 2048, 2049, 2111, 2176, 2177, 2241, 2304)
TRIALS = 10
REPLAYS = 100


def capture(call):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def paired_timings(graphs):
    names = list(graphs)
    samples = {name: [] for name in names}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for trial in range(TRIALS):
        offset = trial % len(names)
        order = names[offset:] + names[:offset]
        if trial % 2:
            order = order[::-1]
        for name in order:
            start.record()
            for _ in range(REPLAYS):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / REPLAYS)
    baseline = samples["current"]
    return {
        name: dict(samples_us=values, median_us=median(values),
                   paired_drop_pct=median(100 * (1 - value / base)
                                          for value, base in zip(values, baseline, strict=True)),
                   wins=sum(value < base for value, base in zip(values, baseline, strict=True)))
        for name, values in samples.items()
    }


@torch.inference_mode()
def run(names):
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    qkv = tuple(torch.empty((1, heads, 256), device="cuda", dtype=torch.bfloat16)
                for heads in (24, 4, 4))
    meta = SimpleNamespace(
        block_table=torch.empty((1, GRAPH_PAGES), device="cuda", dtype=torch.int32),
        seq_lens=torch.empty((1,), device="cuda", dtype=torch.int32),
        slot_mapping=torch.empty((1,), device="cuda", dtype=torch.int64),
    )
    reference = FusedGatherAttention(compact_kv=True, split_attention_v=True)
    ref_cache = make_cache()
    rows, errors, graphs = {}, {}, {}
    for name in names:
        cache = make_cache()
        call = (partial(reference._decode_attention, *qkv, 0, meta, cache)
                if name == "current" else partial(candidate_decode, *qkv, 0, meta, cache, name))
        prime(LENGTHS[0], 5090, meta, qkv, cache, ref_cache)
        try:
            graph, output = capture(call)
            pointer = output.data_ptr()
            snapshots = []
            for index, length in enumerate(LENGTHS):
                prime(length, 5100 + index, meta, qkv, cache, ref_cache)
                graph.replay()
                expected = reference._decode_attention(*qkv, 0, meta, ref_cache)
                assert output.data_ptr() == pointer and output.shape == expected.shape and output.dtype == expected.dtype
                assert torch.isfinite(output).all()
                for pool, row in zip(cache.get_layer_cache(0), qkv[1:], strict=True):
                    assert torch.equal(pool.flatten(0, 1).index_select(0, meta.slot_mapping), row)
                diff = output.float() - expected.float()
                snapshots.append(dict(
                    length=length, different_values=int((output.view(torch.int16) != expected.view(torch.int16)).sum()),
                    values=output.numel(), max_abs=float(diff.abs().max()),
                    relative_l2=float(diff.norm() / expected.float().norm()),
                ))
            graphs[name] = (graph, output, cache)
            rows[name] = snapshots
            print("PREFLIGHT", name, [row["different_values"] for row in snapshots], flush=True)
        except (AssertionError, RuntimeError, ValueError) as exc:
            if name == "current":
                raise
            errors[name] = repr(exc)
            print("ERROR", name, errors[name], flush=True)
    # Let the kernels see the same updated input and physical pages at timing.
    length = 2177
    for _, _, cache in graphs.values():
        prime(length, 6290, meta, qkv, cache, ref_cache)
    timings = paired_timings({name: graph for name, (graph, _, _) in graphs.items()})
    return dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                variants={name: VARIANTS[name] for name in names if name != "current"},
                lengths=LENGTHS, trials=TRIALS, replays_per_trial=REPLAYS, timing_length=length,
                errors=errors, correctness=rows, timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as report:
        json.dump(run(["current", *(args.variant or VARIANTS)]), report, indent=2, allow_nan=False)
        report.write("\n")
