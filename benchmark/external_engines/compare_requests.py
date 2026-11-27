"""Summarize completed single-request trials on the shared public W4 checkpoint."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def compare(directory, mini_report=None):
    summaries = {}
    identity = None
    mini_tokens = None
    for engine in ("mini", "vllm", "sglang"):
        path = mini_report if engine == "mini" and mini_report is not None else directory / f"{engine}.json"
        with path.open() as source:
            result = json.load(source)
        if result.get("engine_timing"):
            raise ValueError("Use uninstrumented trials for the primary comparison")
        if engine != "mini" and result.get("engine") != engine:
            raise ValueError(f"Unexpected engine in {engine}.json")
        workload = [result[key] for key in ("model_sha256", "config_sha256", "prompt_ids")]
        if identity is None:
            identity = workload
        if workload != identity or len(workload[2]) != 128:
            raise ValueError("Checkpoint, model config or prompt differs")
        trials = result["trials"]
        flag = "diagnostic" if engine == "mini" else "warmup"
        if [trial[flag] for trial in trials] != [True] + [False] * 5:
            raise ValueError(f"{engine} needs one warmup and five measured requests")
        tokens = trials[0]["token_ids"]
        if len(tokens) != 20 or any(trial["token_ids"] != tokens for trial in trials):
            raise ValueError(f"{engine} generated incomplete or unstable token IDs")
        if engine != "mini" and not all(trial["passed"] is True for trial in trials):
            raise ValueError(f"{engine} reported a failed trial")
        if engine == "mini":
            mini_tokens = tokens
            mini_backend = result.get("gemm_backend", "bn32")
        times = [trial["total_ms"] for trial in trials[1:]]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{engine} has invalid timing")
        different = [i for i, (a, b) in enumerate(zip(tokens, mini_tokens)) if a != b]
        summaries[engine] = dict(request_ms=times, median_ms=median(times),
                                 min_ms=min(times), max_ms=max(times),
                                 different_token_indices_vs_mini=different)
        # Includes Prefill and all 20 generated IDs in a single resident request.
        output_rates = [1000 * len(tokens) / t for t in times]
        summaries[engine]["median_request_output_tokens_per_s"] = median(output_rates)
        if engine != "mini":
            mini_ms = summaries["mini"]["median_ms"]
            external_ms = summaries[engine]["median_ms"]
            summaries[engine]["median_request_ms_over_mini"] = external_ms / mini_ms
            summaries[engine]["mini_request_latency_reduction_pct_vs_external"] = 100 * (1 - mini_ms / external_ms)
    return dict(mini_gemm_backend=mini_backend, model_sha256=identity[0], config_sha256=identity[1], prompt_ids=identity[2],
                metric="synchronous 128-input / 20-output token request completion", engines=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mini-report", type=Path, help="Alternate Mini run on the same checkpoint and prompt")
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, args.mini_report), indent=2))
