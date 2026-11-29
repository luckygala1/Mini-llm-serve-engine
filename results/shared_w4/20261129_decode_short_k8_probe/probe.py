"""Probe bitwise equivalence and Graph timing for short-bucket K8 Attention."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.attention.paged_k8 import load_paged_k8
from mini_llm.ops import _paged_attention_k8


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accuracy(reference, candidate, length, sample):
    finite = bool(torch.isfinite(reference).all() & torch.isfinite(candidate).all())
    matches = (reference.view(torch.int16) == candidate.view(torch.int16))
    return dict(length=length, sample=sample, finite=finite,
                mismatches=int((~matches).sum()),
                max_abs=float((reference.float() - candidate.float()).abs().max()) if finite else None)


def benchmark(graphs, names):
    samples = {name: [] for name in names}
    for turn in range(10):
        for name in names if turn % 2 == 0 else names[::-1]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / (16 * 16))
    base, k8 = (samples[name] for name in names)
    drops = [100 * (1 - new / old) for old, new in zip(base, k8, strict=True)]
    return dict(samples_us=samples, median_us={name: median(times) for name, times in samples.items()},
                paired_drops_pct=drops, paired_drop_pct=median(drops), wins=sum(drop > 0 for drop in drops))


def case(bucket, k8):
    names = ("varlen_sdpa", "paged_k8")
    dtype = torch.bfloat16
    generator = torch.Generator(device="cuda").manual_seed(509000 + bucket)
    pages = bucket // 16
    pool_pages = 2 * pages
    options = dict(generator=generator, device="cuda", dtype=dtype)
    table = torch.full((1, pages), -1, device="cuda", dtype=torch.int32)
    seq_len = torch.zeros(1, device="cuda", dtype=torch.int32)
    meta = SimpleNamespace(block_table=table, seq_lens=seq_len)
    inputs = [(torch.randn((1, 24, 256), **options),
               torch.randn((pool_pages, 16, 4, 256), **options),
               torch.randn((pool_pages, 16, 4, 256), **options)) for _ in range(16)]
    addresses = tuple(t.data_ptr() for t in (table, seq_len))
    functions = {
        names[0]: lambda q, k, v: FusedGatherAttention._varlen_sdpa(q, k, v, meta, bucket),
        names[1]: lambda q, k, v: k8(q, k, v, meta),
    }

    def set_length(length, *, replace):
        count = (length + 15) // 16
        seq_len.fill_(length)
        indices = torch.randperm(pool_pages, generator=generator, device="cuda")[:count]
        table.fill_(-1)
        table[0, :count].copy_(indices)
        if replace:
            for q, _, _ in inputs:
                q.normal_(generator=generator)
        assert tuple(t.data_ptr() for t in (table, seq_len)) == addresses

    set_length(128, replace=False)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for fn in functions.values():
            for operands in inputs:
                fn(*operands)
    torch.cuda.current_stream().wait_stream(warmup)
    graphs, output = {}, {}
    for name, fn in functions.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            results = [fn(*operands) for operands in inputs]
        graphs[name], output[name] = graph, results
    pointers = {name: [x.data_ptr() for x in rows] for name, rows in output.items()}

    lengths = [1, 16, 17, 63, 64, 65, 127, 128, 129, 146, 159, 160]
    if bucket == 384:
        lengths += [161, 176, 191, 192, 193, 255, 256, 257, 319, 320, 383, 384]
    tests = []
    for length in lengths:
        set_length(length, replace=True)
        for graph in graphs.values():
            graph.replay()
        for layer, (reference, candidate) in enumerate(zip(*output.values(), strict=True)):
            tests.append(accuracy(reference, candidate, length, layer))
        assert all([x.data_ptr() for x in output[name]] == pointers[name] for name in names)

    numeric_gate = all(row["finite"] and row["mismatches"] == 0 for row in tests)
    timing = {}
    if numeric_gate:
        for length in (129, 146, 160) if bucket == 160 else (161, 192, 256, 383):
            set_length(length, replace=True)
            for graph in graphs.values():
                for _ in range(6):
                    graph.replay()
            torch.cuda.synchronize()
            timing[str(length)] = benchmark(graphs, names)
    return dict(bucket=bucket, trials=tests, numeric_gate=numeric_gate, timing=timing)


@torch.inference_mode()
def run(output):
    assert torch.cuda.get_device_capability() == (12, 0)
    k8 = load_paged_k8()
    report = dict(complete=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  binary_sha256=sha256(_paged_attention_k8.__file__), cases={})
    for bucket in (160, 384):
        result = case(bucket, k8)
        report["cases"][str(bucket)] = result
        mismatched = sum(row["mismatches"] > 0 for row in result["trials"])
        print("SHORT_K8_BUCKET", bucket, "exact", result["numeric_gate"], "mismatched_replays",
              mismatched, "/", len(result["trials"]), flush=True)
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("SHORT_K8_PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    run(args.output)
