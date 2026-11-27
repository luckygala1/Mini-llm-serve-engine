"""Measure synchronous offline single-request completion at the token-ID API."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def run(args):
    _, prompt = verified_inputs(args.model, args.prompt_artifact)
    model = str(args.model.resolve())
    if args.engine == "vllm":
        from vllm import LLM, SamplingParams
        engine = LLM(model=model, dtype="bfloat16", max_model_len=160, max_num_seqs=1,
                     enable_prefix_caching=False, skip_tokenizer_init=True)
        params = SamplingParams(temperature=0, max_tokens=20, ignore_eos=True, detokenize=False)

        def generate():
            response = engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
            return list(response[0].outputs[0].token_ids)
    else:
        from sglang import Engine
        engine = Engine(model_path=model, dtype="bfloat16", context_length=160,
                        max_running_requests=1, disable_radix_cache=True, skip_tokenizer_init=True)
        params = dict(temperature=0, max_new_tokens=20, ignore_eos=True)

        def generate():
            return list(engine.generate(input_ids=prompt, sampling_params=params)["output_ids"])

    report = dict(engine=args.engine, version=version(args.engine), model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, prompt_ids=prompt, trials=[])
    try:
        for index in range(6):
            start = perf_counter_ns()
            tokens = generate()
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            valid = len(tokens) == 20 and (index == 0 or tokens == report["trials"][0]["token_ids"])
            report["trials"].append(dict(warmup=index == 0, total_ms=elapsed_ms,
                                         token_ids=tokens, passed=valid))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if not valid:
                raise ValueError("Output count or repeated greedy IDs differ")
    finally:
        if args.engine == "sglang":
            engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    for flag in ("model", "prompt-artifact", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    run(args)
