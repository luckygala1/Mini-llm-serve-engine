"""Trace the Prefill of the second shared-checkpoint request."""
import argparse
import json
from pathlib import Path

import torch

import run_shared_mini as benchmark

assemble = benchmark.assemble_hybrid_engine


def trace_engine(*args, **kwargs):
    engine = assemble(*args, **kwargs)
    step = engine.step
    modules = [
        (name, module)
        for name, module in engine.model_runner.model.named_modules()
        if isinstance(module, (benchmark.Int4Linear, torch.nn.Linear))
    ]
    count = 0

    def traced_step(*args, **kwargs):
        nonlocal count
        count += 1
        if count != 21:
            return step(*args, **kwargs)
        torch.cuda.synchronize()
        hooks = []
        observed = {}

        def enter(name, module, inputs):
            n, k = module.out_features, module.in_features
            observed[name] = dict(n=n, k=k, rows=inputs[0].numel() // k,
                                  backend=getattr(module, "gemm_backend", "dense"))
            torch.cuda.nvtx.range_push("projection/" + name)

        def leave(*_):
            torch.cuda.nvtx.range_pop()

        for name, module in modules:
            hooks.append(module.register_forward_pre_hook(
                lambda m, inputs, name=name: enter(name, m, inputs)))
            hooks.append(module.register_forward_hook(leave))
        torch.cuda.cudart().cudaProfilerStart()
        try:
            result = step(*args, **kwargs)
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
            for hook in hooks:
                hook.remove()
        Path("projection_manifest.json").write_text(json.dumps(observed, indent=2))
        return result

    engine.step = traced_step
    return engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-artifact", type=Path, required=True)
    args = parser.parse_args()
    benchmark.assemble_hybrid_engine = trace_engine
    benchmark.run(args.model, args.prompt_artifact, Path("profile_requests.json"),
                  "ordered_prefill_gate_up64")
