# Benchmark Guide

This directory contains the project's benchmark and profiling entry points. Historical raw outputs are archived under `results/`; do not delete them as cleanup because they preserve the evidence behind optimization decisions and reported numbers.

## Main benchmark groups

- `external_engines/`: fixed-workload comparison helpers for Mini Engine, vLLM and SGLang.
- `profiling/`: CUDA Graph node timing and Decode profile analysis.
- `prefill/`: Prefill trace comparison and analysis.
- `reference_backends/`: pinned Token Rush reference backend used for isolated kernel comparisons.
- `experiments/`: focused kernel experiments such as paired Gate/Up and fixed-K layouts.
- `benchmark_int4_gemv.py`, `benchmark_gate_up_epilogue.py`, `benchmark_gdn_conv_update.py`: operator-level microbenchmarks.
- `check_decode_quality.py`: fixed-input Decode quality and logits comparison.

## Frozen ordinary-inference evaluation

The latest ordinary-inference acceptance commands and their exact environment are documented in:

- [Token Rush ordinary-inference comparison](../docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md)
- [RTX 5090 frozen results](../results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md)

The comparison is single-request, greedy Decode. It is not a multi-user throughput benchmark. Read the report's TTFT and E2E sections as well as steady-state TPOT; do not infer full-request superiority from Decode throughput alone.

## Cleanup policy

- Keep raw `results/` artifacts, source hashes, logs and negative experiments.
- Keep legacy Qwen2.5 runner files while they are part of the original educational Mini-vLLM path or are referenced by tests and examples.
- Remove a benchmark or compatibility shim only after checking imports, CLI references, test coverage and historical reproduction commands.
