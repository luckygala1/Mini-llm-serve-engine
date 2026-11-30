"""Compare one FLA recurrent layer with independent fixed-address state storage."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch

from mini_llm.engine.gdn_state_manager import GDNLayerState
from mini_llm.models.qwen3_5.ops import delta_forward
from mini_llm.ops.gdn_inplace_state import FLA_SOURCE_SHA256, load_inplace_recurrent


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
        result = fn()
    return graph, result


def inputs(rng):
    q, k, v = torch.randn((3, 1, 1, 48, 128), device="cuda", dtype=torch.bfloat16, generator=rng) / 8
    decay = -torch.rand((1, 1, 48), device="cuda", generator=rng) / 4
    beta = torch.rand(decay.shape, device="cuda", dtype=torch.bfloat16, generator=rng) / 4
    return q, k, v, decay, beta


@torch.inference_mode()
def run(output):
    assert torch.cuda.get_device_capability() == (12, 0)
    candidate = load_inplace_recurrent()
    rng = torch.Generator(device="cuda").manual_seed(509141)
    input_buffers = inputs(rng)
    initial = torch.randn((1, 48, 128, 128), device="cuda", generator=rng) / 32
    states = (initial.clone(), initial.clone())
    state_ptrs = [v.data_ptr() for v in states]
    wrapped = GDNLayerState(conv=None, recurrent=states[0], initialized=True)

    def step(optimized):
        if optimized:
            return candidate(*input_buffers, states[1])
        result, state = delta_forward(*input_buffers, wrapped, "transformers")
        assert state.data_ptr() != states[0].data_ptr()
        states[0].copy_(state)
        return result

    graphs = [capture(partial(step, optimized)) for optimized in (False, True)]
    for state in states:
        state.copy_(initial)
    rows = []
    for iteration in range(32):
        for old, new in zip(input_buffers, inputs(rng), strict=True):
            old.copy_(new)
        for graph, _ in graphs:
            graph.replay()
        assert state_ptrs == [v.data_ptr() for v in states]
        a, b = (result for _, result in graphs)
        out_errors = int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
        state_errors = int((states[0].view(torch.int32) != states[1].view(torch.int32)).count_nonzero())
        finite = all(bool(torch.isfinite(x).all()) for x in (a, b, *states))
        rows.append(dict(replay=iteration+1, output_mismatches=out_errors, state_mismatches=state_errors,
                         finite=finite, nontrivial=bool((states[0] != initial).any())))
    exact = all(r["finite"] and r["nontrivial"] and r["output_mismatches"] == r["state_mismatches"] == 0
                for r in rows)
    samples = []
    if exact:
        for index in range(6):
            pair = {}
            for arm in ((0, 1) if index % 2 == 0 else (1, 0)):
                states[arm].copy_(initial)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(64):
                    graphs[arm][0].replay()
                end.record()
                end.synchronize()
                pair["candidate" if arm else "control"] = start.elapsed_time(end) * 1000 / 64
            samples.append(pair)
    delta = [1 - p["candidate"] / p["control"] for p in samples]
    output.write_text(json.dumps(dict(fla_source_sha256=FLA_SOURCE_SHA256, per_replay=rows,
                                      exact=exact, timing_us=samples, paired_drop=median(delta) if delta else None,
                                      wins=sum(x > 0 for x in delta), eligible=bool(delta and sum(x > 0 for x in delta) >= 5 and median(delta)>0),
                                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)),
                                 indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error("Choose a new output path")
    run(opts.output)
