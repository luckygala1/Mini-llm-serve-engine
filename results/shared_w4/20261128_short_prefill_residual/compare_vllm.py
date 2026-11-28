"""Run vLLM on the exact two short prompts and compare the token-ID boundary."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from vllm import LLM, SamplingParams

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def main(args):
    verified_inputs(args.model, args.prompt_artifact)
    mini = json.loads(args.mini.read_text())
    assert mini["complete"]
    assert (mini["model_sha256"], mini["config_sha256"]) == (MODEL_SHA, CONFIG_SHA)
    prompts = mini["prompts"]
    assert {k: len(v) for k, v in prompts.items()} == {"math49": 49, "wiki97": 97}
    engine = LLM(model=str(args.model.resolve()), dtype="bfloat16", max_model_len=160,
                 max_num_seqs=1, enable_prefix_caching=False, skip_tokenizer_init=True,
                 disable_log_stats=True)
    params = SamplingParams(temperature=0, max_tokens=20, ignore_eos=True, detokenize=False)
    result = dict(engine="vllm", version=version("vllm"), model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, prompts=prompts, cases={}, complete=False)
    for name, ids in prompts.items():
        measured = [row for row in mini["trials"] if row["prompt"] == name
                    and row["candidate"] and not row["diagnostic"] and not row["seed"]]
        assert len(measured) == 6
        reference = measured[0]["token_ids"]
        assert len(reference) == 20 and all(row["token_ids"] == reference for row in measured)
        trials = []
        for index in range(7):
            start = perf_counter_ns()
            response = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            tokens = list(response[0].outputs[0].token_ids)
            elapsed = (perf_counter_ns() - start) / 1e6
            assert len(tokens) == 20 and tokens == (trials[0]["token_ids"] if trials else tokens)
            trials.append(dict(warmup=index == 0, total_ms=elapsed,
                               token_ids=tokens, matches_mini=tokens == reference))
        mini_ms = median(row["total_ms"] for row in measured)
        vllm_ms = median(row["total_ms"] for row in trials[1:])
        first_difference = next((i for i, (a,b) in enumerate(zip(reference, tokens),1) if a != b), None)
        result["cases"][name] = dict(mini_median_ms=mini_ms, vllm_median_ms=vllm_ms,
            mini_over_vllm=mini_ms/vllm_ms, mini_token_ids=reference,
            first_differing_output=first_difference, trials=trials)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompt-artifact", "mini", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    main(args)
