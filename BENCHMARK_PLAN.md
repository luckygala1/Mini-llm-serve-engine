
# Mini-vLLM Benchmark Plan

Recommended metrics:

1. Single request:
- TTFT
- TPOT
- output tokens/s
- peak GPU memory

2. Continuous batching:
- concurrency 1/2/4/8
- throughput
- average latency
- P99 latency

3. Prefix cache:
- compare repeated prompt TTFT with and without cache reuse

Current run.py is preserved because the Qwen2.5 smoke path has already been validated.
