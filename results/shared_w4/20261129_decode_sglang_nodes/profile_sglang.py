"""Profile 32 steady SGLang Decode Graph replays using the exact 128-token case."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from raw_decode import NEW_TOKENS, save
from run_sglang import collect, open_engine
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


START_AFTER_OUTPUT = 33
STEPS = 32
SG_VERSION = "0.5.23"
CASE = "repeat128"


def audit_scheduler_window():
    """Verify the scheduled CUDA Profiler interval in the SGLang worker."""
    from sglang.srt.managers.scheduler_components.profiler_manager import SchedulerProfilerManager

    predicate = SchedulerProfilerManager._profile_batch_predicate
    relative_forward = 0
    prompt_decode = 0

    def checked(self, batch):
        nonlocal relative_forward, prompt_decode
        relative_forward += 1
        if batch.forward_mode.is_prefill():
            prompt_decode = 0
        elif batch.forward_mode.is_decode():
            prompt_decode += 1
        current = self.get_forward_ct()
        if current in (self.profiler_start_forward_ct, self.profiler_target_forward_ct):
            at_start = current == self.profiler_start_forward_ct
            expected = START_AFTER_OUTPUT if at_start else START_AFTER_OUTPUT + STEPS
            if current != relative_forward or not batch.forward_mode.is_decode() or batch.batch_size() != 1:
                raise RuntimeError(f"Unexpected profile batch at scheduler forward {current}")
            if prompt_decode != expected:
                raise RuntimeError(f"Expected Decode forward {expected}, saw {prompt_decode}")
            print(f"SGLANG_PROFILE_{'START' if at_start else 'STOP'} forward={current} "
                  f"decode={prompt_decode} batch=1", flush=True)
        return predicate(self, batch)

    SchedulerProfilerManager._profile_batch_predicate = checked


# The SGLang scheduler imports the main entry point in its spawned process.
if os.environ.get("SGLANG_PROFILE_V2") == "0":
    audit_scheduler_window()


def run(args):
    if os.environ.get("SGLANG_PROFILE_V2") != "0" or version("sglang") != SG_VERSION:
        raise RuntimeError(f"Use SGLang {SG_VERSION} with SGLANG_PROFILE_V2=0")
    verified_inputs(args.model, args.prompt_artifact)
    mini = json.loads(args.mini.read_text())
    assert mini["complete"] and mini["model_sha256"] == MODEL_SHA and mini["config_sha256"] == CONFIG_SHA
    assert mini["timed_output_boundary"] == [33, 240]
    prompts = mini["prompts"]
    ids = prompts[CASE]
    expected = mini["cases"][CASE]["trials"][0]["token_ids"]
    assert len(ids) == 128 and len(expected) == NEW_TOKENS

    engine = open_engine(args.model, prompts)
    try:
        warm = collect(engine, ids)
        assert warm["token_ids"] == expected
        # The short warmup is one Prefill plus 255 Decode forwards. In the
        # profiled request, the first Decode forward produces output #2.
        first_forward = NEW_TOKENS + START_AFTER_OUTPUT + 1
        engine.start_profile(start_step=first_forward, num_steps=STEPS,
                             activities=["CUDA_PROFILER"], output_dir=str(args.output.parent))
        captured = collect(engine, ids, allow_coalescing=True)
        assert captured["token_ids"] == expected
    finally:
        engine.shutdown()

    for item in (warm, captured):
        for key in set(item) - {"token_ids", "timestamps_ns", "max_stream_chunk"}:
            del item[key]
    report = dict(complete=True, engine="sglang", version=SG_VERSION, profile=True,
                  model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, prompt=ids, case=CASE,
                  profile_after_output=START_AFTER_OUTPUT, graph_steps_requested=STEPS,
                  absolute_profile_first_forward=first_forward,
                  warmup=warm, captured=captured)
    save(args.output, report)
    print("SGLANG_NODE_PROFILE_INFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "prompt-artifact", "mini", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    run(args)
