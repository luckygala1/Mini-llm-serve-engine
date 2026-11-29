"""Capture vLLM GPU kernels for 32 CPU-visible steps of the fixed long prompt."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def run(args):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    _, short = verified_inputs(args.model, args.prompt_artifact)
    baseline = json.loads(args.baseline.read_text())
    assert baseline["complete"] and baseline["engine"] == "vllm"
    assert baseline["model_sha256"] == MODEL_SHA and baseline["config_sha256"] == CONFIG_SHA
    assert baseline["prompts"]["repeat128"] == short and version("vllm") == baseline["version"]
    ids = baseline["prompts"]["wiki2048"]
    expected = baseline["cases"]["wiki2048"]["trials"][0]["token_ids"]
    assert len(ids) == 2048 and len(expected) == 256
    llm = LLM(model=str(args.model), dtype="bfloat16", max_model_len=len(ids)+256, max_num_seqs=1,
              enable_prefix_caching=False, skip_tokenizer_init=True, disable_log_stats=True,
              profiler_config={"profiler": "cuda"})
    engine = llm.llm_engine
    params = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True,
                            detokenize=False, output_kind=RequestOutputKind.DELTA)

    def request(name, capture=False):
        engine.add_request(name, {"prompt_token_ids": ids}, params)
        tokens = []
        started = False
        finished = False
        steps = 0
        try:
            while engine.has_unfinished_requests():
                if capture and len(tokens) == 33 and not started:
                    llm.start_profile()
                    started = True
                    print("PROFILE_RANGE_BEGIN after_output=33", flush=True)
                outputs = engine.step()
                new = []
                for item in outputs:
                    assert item.request_id == name
                    new.extend(item.outputs[0].token_ids)
                assert len(new) <= 1
                tokens.extend(new)
                if started and not finished:
                    assert len(new) == 1
                    steps += 1
                    if len(tokens) == 65:
                        llm.stop_profile()
                        finished = True
                        print("PROFILE_RANGE_END after_output=65", flush=True)
        finally:
            if started and not finished:
                llm.stop_profile()
        assert tokens == expected
        assert steps == (32 if capture else 0)
        return tokens

    request("warmup")
    captured = request("profile", capture=True)
    report = dict(complete=True, version=version("vllm"), model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, prompt_ids=ids, token_ids=captured,
                  first_visible_output=33, last_visible_output=65, recorded_decode_steps=32)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print("VLLM_FIXED_WINDOW_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "prompt-artifact", "baseline", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    run(args)
