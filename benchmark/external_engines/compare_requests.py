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


def summarize_samples(samples):
    if len(samples) != 5 or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Expected five positive finite timing samples")
    return dict(samples=samples, median=median(samples), minimum=min(samples), maximum=max(samples))


def diagnostic_summary(directory, diagnostic_dir, mini_report=None):
    # Validate the uninstrumented controls before pairing instrumented trials.
    primary = compare(directory, mini_report)
    mini = json.loads((mini_report or directory / "mini.json").read_text())
    measured = mini["trials"][1:]
    diagnostics = {"mini": {key: summarize_samples([row[key] for row in measured])
                            for key in ("ttft_ms", "tpot_including_first_decode_ms", "tpot_steady_ms")}}
    for engine in ("vllm", "sglang"):
        control = json.loads((directory / f"{engine}.json").read_text())
        run = json.loads((diagnostic_dir / f"{engine}.json").read_text())
        for field in ("engine", "version", "model_sha256", "config_sha256", "prompt_ids"):
            if run[field] != control[field]:
                raise ValueError(f"{engine} diagnostic differs from control in {field}")
        rows = run["trials"]
        if run.get("engine_timing") is not True or [r["warmup"] for r in rows] != [True] + [False]*5:
            raise ValueError(f"{engine} diagnostic is incomplete or lacks instrumentation")
        for row, baseline in zip(rows, control["trials"]):
            if row["passed"] is not True or row["token_ids"] != baseline["token_ids"]:
                raise ValueError(f"{engine} diagnostic tokens differ from validated control")
        diagnostics[engine] = {key: summarize_samples([row["framework_timing"][key] for row in rows[1:]])
                               for key in ("ttft_ms", "tpot_ms")}
        diagnostics[engine]["version"] = run["version"]
    return dict(primary=primary, within_engine_diagnostics_ms=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mini-report", type=Path, help="Alternate Mini run on the same checkpoint and prompt")
    parser.add_argument("--diagnostic-dir", type=Path, help="Separate instrumented vllm.json and sglang.json")
    args = parser.parse_args()
    result = (diagnostic_summary(args.directory, args.diagnostic_dir, args.mini_report)
              if args.diagnostic_dir else compare(args.directory, args.mini_report))
    print(json.dumps(result, indent=2))
