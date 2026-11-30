"""Check the Paged K8 reduction epilogue's rounding and Graph latency."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from mini_llm.attention.paged_k8 import _rounded_gate, load_paged_k8, merge_tiles


@triton.jit
def gate_values(GATE, OUTPUT, count: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    g = tl.load(GATE + j, j < count, other=0)
    tl.store(OUTPUT + j, _rounded_gate(tl.full((256,), 1.0, tl.float32), g), j < count)


def tensor_equal(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


def check_sigmoid():
    gate = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)]
    result = torch.empty_like(gate)
    gate_values[(triton.cdiv(gate.numel(), 256),)](gate, result, gate.numel())
    expected = torch.sigmoid(gate)
    n = int((expected.view(torch.int16) != result.view(torch.int16)).sum())
    return dict(finite_inputs=gate.numel(), bitwise_mismatches=n)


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


def attention_case(blocks, rng):
    sides = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    q = torch.randn((1, 24, 256), **sides) / 2
    gate = torch.randn(q.shape, **sides)
    keys = torch.randn((blocks + 5, 16, 4, 256), **sides)
    values = torch.randn(keys.shape, **sides)
    table = torch.randperm(blocks+5, device="cuda", generator=rng)[:blocks].int().contiguous()[None]
    length = torch.full((1,), blocks*16, dtype=torch.int32, device="cuda")
    meta = SimpleNamespace(block_table=table, seq_lens=length)
    decode = load_paged_k8()

    def control():
        return decode(q, keys, values, meta) * torch.sigmoid(gate)

    a_graph, a = capture(control)
    b_graph, b = capture(partial(decode, q, keys, values, meta, gate=gate))
    checks = []
    for trim in (0, 1, 16, 31, 62, 129):
        q.normal_(generator=rng)
        gate.normal_(generator=rng).mul_(1 + trim/64)
        length.fill_(blocks*16-trim)
        a_graph.replay()
        b_graph.replay()
        checks.append(dict(length=blocks*16-trim, exact=tensor_equal(a, b),
                           finite=bool(torch.isfinite(a).all() & torch.isfinite(b).all())))
    return checks


def measure(tiles, rng):
    opts = dict(device="cuda", dtype=torch.float32, generator=rng)
    partials = torch.randn((16, 24, tiles, 256), **opts)
    prefixes = torch.zeros((16, 24, tiles), device="cuda")
    sums = torch.rand((16, 24, tiles, 4), **opts)
    gates = torch.randn((16, 24, 256), **opts).bfloat16()
    outputs = [torch.empty_like(gates), torch.empty_like(gates)]

    def merge(fused, layer):
        kernel = merge_tiles[(24,)](partials[layer], sums[layer], prefixes[layer], outputs[int(fused)][layer],
                                    tiles, gates[layer] if fused else None, num_warps=4, enable_fp_fusion=False)
        return kernel

    resources = {}
    for fused in (False, True):
        kernel = merge(fused, 0)
        resources["candidate" if fused else "control"] = dict(
            registers=kernel.n_regs, spills=kernel.n_spills, shared_bytes=kernel.metadata.shared)

    def run(fused):
        result = []
        for layer in range(16):
            merge(fused, layer)
            out = outputs[int(fused)][layer]
            if not fused:
                out = out * torch.sigmoid(gates[layer])
            result.append(out)
        return result

    arms = [capture(partial(run, fused)) for fused in (False, True)]
    for graph, _ in arms:
        graph.replay()
    assert all(tensor_equal(a, b) for a, b in zip(arms[0][1], arms[1][1], strict=True))
    samples = []
    for i in range(6):
        row = {}
        for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(64):
                arms[arm][0].replay()
            end.record()
            end.synchronize()
            row["candidate" if arm else "control"] = start.elapsed_time(end) * 1000/64
        samples.append(row)
    changes = [1-r["candidate"]/r["control"] for r in samples]
    return dict(tiles=tiles, samples_us=samples, paired_drop=median(changes),
                wins=sum(x>0 for x in changes), resources=resources)


@torch.inference_mode()
def run(output):
    assert torch.cuda.get_device_capability() == (12, 0)
    rng = torch.Generator(device="cuda").manual_seed(509131)
    sigmoid = check_sigmoid()
    checks = {n: attention_case(n, rng) for n in (128, 144)}
    exact = sigmoid["bitwise_mismatches"] == 0 and all(
        c["exact"] and c["finite"] for rows in checks.values() for c in rows)
    bench = [measure(t, rng) for t in (16, 18, 32)] if exact else []
    eligible = exact and all(r["wins"] >= 5 and r["paired_drop"] > 0 for r in bench)
    output.write_text(json.dumps(dict(sigmoid=sigmoid, correctness=checks, benchmark=bench, eligible=eligible,
                                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)),
                                 indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    run(args.output)
