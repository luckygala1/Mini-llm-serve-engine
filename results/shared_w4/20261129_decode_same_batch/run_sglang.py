"""Same-checkpoint raw Decode with an isolated SGLang Marlin adapter."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter_ns

from sglang_pad import install

# The scheduler is spawned and imports this main module again.
install()

from raw_decode import FIRST, LAST, NEW_TOKENS, metrics, save
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def open_engine(model, prompts):
    from sglang import Engine

    return Engine(model_path=str(model), dtype="bfloat16",
                  context_length=max(map(len, prompts.values())) + NEW_TOKENS + 32, max_running_requests=1,
                  disable_radix_cache=True, skip_tokenizer_init=True, enable_metrics=False,
                  stream_interval=1)


def collect(engine, ids, *, allow_coalescing=False):
    params = dict(temperature=0, max_new_tokens=NEW_TOKENS, ignore_eos=True)
    start = perf_counter_ns()
    tokens, marks = [], []
    max_chunk = 0
    for response in engine.generate(input_ids=ids, sampling_params=params, stream=True):
        output = list(response["output_ids"])
        assert output[:len(tokens)] == tokens
        count = len(output) - len(tokens)
        assert count >= 0
        if not allow_coalescing:
            assert count in (0, 1), f"Unexpected output coalescing: {count}"
        max_chunk = max(count, max_chunk)
        marks.extend([perf_counter_ns() - start] * count)
        tokens = output
    assert len(tokens) == NEW_TOKENS
    if allow_coalescing:
        return dict(token_ids=tokens, timestamps_ns=marks, max_stream_chunk=max_chunk)
    return dict(token_ids=tokens, timestamps_ns=marks, ttft_ms=marks[0] / 1e6, **metrics(marks))


def run(args):
    verified_inputs(args.model, args.prompt_artifact)
    mini = json.loads(args.mini.read_text())
    assert mini["complete"] and mini["model_sha256"] == MODEL_SHA and mini["config_sha256"] == CONFIG_SHA
    prompts = mini["prompts"]
    engine = open_engine(args.model, prompts)
    report = dict(engine="sglang", version=version("sglang"), model_sha256=MODEL_SHA,
        config_sha256=CONFIG_SHA, prompts=prompts, timed_output_boundary=[FIRST,LAST], kv_dtype="bfloat16",
        marlin="symmetric g128 N96 padded to 128 and sliced, in-process compatibility patch", cases={},
        complete=False)
    try:
        for name, ids in prompts.items():
            case = dict(trials=[])
            report["cases"][name] = case
            for i in range(len(mini["cases"][name]["trials"])+1):
                item = collect(engine, ids)
                tokens = item["token_ids"]
                if not i:
                    case["warmup"] = item
                else:
                    reference = case["warmup"]["token_ids"]
                    diff = next((j for j,(a,b) in enumerate(zip(tokens,reference),1) if a != b), None)
                    item["first_difference_vs_warmup"] = diff
                    case["trials"].append(item)
                    if diff is not None:
                        print(f"SGLANG_GREEDY_DIVERGENCE {name} trial={i} output={diff}", flush=True)
                print(f"SGLANG_COMPLETE {name} repetition={i} tpot={item['tpot_ms']:.4f}", flush=True)
                save(args.output, report)
    finally:
        engine.shutdown()
    report["complete"] = True
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model","prompt-artifact","mini","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    run(args)
