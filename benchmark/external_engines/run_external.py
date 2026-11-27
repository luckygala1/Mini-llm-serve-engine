"""Measure synchronous offline single-request completion at the token-ID API."""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def engine_times(engine, response, count):
    """Framework-internal metrics, with explicit clock domains and boundaries."""
    if count < 2:
        raise ValueError("Decode TPOT requires at least two output tokens")
    if engine == "vllm":
        stats = response[0].metrics
        first, last = stats.first_token_ts, stats.last_token_ts
        ttft = stats.first_token_latency
        if first <= 0 or last <= first:
            raise ValueError("Missing vLLM engine-core timing")
        tpot = (last - first) / (count - 1)
        raw = dict(first_core_ts=first, last_core_ts=last, first_token_latency=ttft)
    else:
        meta = response["meta_info"]
        # Non-streaming SGLang may receive all tokens in one batch. Check
        # that it used the scheduler's prefill timestamp for the first token.
        raw = {name: meta[name] for name in (
            "prefill_finished_time", "request_received_ts", "request_finished_ts",
            "first_token_latency", "decode_throughput")}
        ttft = raw["first_token_latency"]
        scheduler_ttft = raw["prefill_finished_time"] - raw["request_received_ts"]
        if scheduler_ttft <= 0 or abs(ttft - scheduler_ttft) > 0.001:
            raise ValueError("SGLang first token could not be attributed to prefill")
        rate = raw["decode_throughput"]
        if rate <= 0:
            raise ValueError("Missing SGLang decode throughput")
        tpot = 1 / rate
    if not all(math.isfinite(x) for x in (*raw.values(), ttft, tpot)) or min(ttft, tpot) <= 0:
        raise ValueError("Invalid framework timing")
    return dict(ttft_ms=1000*ttft, tpot_ms=1000*tpot, raw_seconds_or_rates=raw)


def run(args):
    _, prompt = verified_inputs(args.model, args.prompt_artifact)
    model = str(args.model.resolve())
    if args.engine == "vllm":
        from vllm import LLM, SamplingParams
        engine = LLM(model=model, dtype="bfloat16", max_model_len=160, max_num_seqs=1,
                     enable_prefix_caching=False, skip_tokenizer_init=True,
                     disable_log_stats=not args.engine_timing)
        params = SamplingParams(temperature=0, max_tokens=20, ignore_eos=True, detokenize=False)

        def generate():
            response = engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
            return list(response[0].outputs[0].token_ids), response
    else:
        from sglang import Engine
        engine = Engine(model_path=model, dtype="bfloat16", context_length=160,
                        max_running_requests=1, disable_radix_cache=True, skip_tokenizer_init=True,
                        enable_metrics=args.engine_timing)
        params = dict(temperature=0, max_new_tokens=20, ignore_eos=True)

        def generate():
            response = engine.generate(input_ids=prompt, sampling_params=params)
            return list(response["output_ids"]), response

    report = dict(engine=args.engine, version=version(args.engine), model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, prompt_ids=prompt, engine_timing=args.engine_timing, trials=[])
    try:
        for index in range(6):
            start = perf_counter_ns()
            tokens, response = generate()
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            valid = len(tokens) == 20 and (index == 0 or tokens == report["trials"][0]["token_ids"])
            report["trials"].append(dict(warmup=index == 0, total_ms=elapsed_ms,
                                         token_ids=tokens, passed=valid))
            if args.engine_timing:
                report["trials"][-1]["framework_timing"] = engine_times(args.engine, response, len(tokens))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if not valid:
                raise ValueError("Output count or repeated greedy IDs differ")
    finally:
        if args.engine == "sglang":
            engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    parser.add_argument("--engine-timing", action="store_true",
                        help="Separate diagnostic with framework statistics enabled")
    for flag in ("model", "prompt-artifact", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    run(args)
