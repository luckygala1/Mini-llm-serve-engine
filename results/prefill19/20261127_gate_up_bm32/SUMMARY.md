# Prefill-19 · BM32 on 128-token MLP gate and up projections

Prefill-17 correlated gate and up with 194.682 and 194.581 ms on the optimized Prefill trace. Each role runs 64 times, with N=17408 and K=5120. Prefill-18 validated the 32-row tile on the complementary MLP down shape. This experiment tests whether the same weight-tile reuse helps gate/up on that workload.

The original 401-linear model was loaded once. Both arms used the Prefill-18 BM32 implementation for all 64 down projections and the Prefill-16/17 stack for the other operators. The candidate alone switched the 128 multi-row gate/up projections from ordered BM16 to ordered BM32. Decode GEMV routing and stacked Decode weights were identical. The previously built SM120 binary was verified against its SHA256 before use.

| Metric | Gate/up BM16 median ms | Gate/up BM32 median ms | Median paired latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| One gate or up projection | 3.446 | 2.652 | 23.05% | 8/8 |
| First token | 888.191 | 799.647 | 9.99% | 6/6 |
| Complete 20-token request | 1266.879 | 1212.210 | 4.43% | 6/6 |
| Steady Decode TPOT | 14.351 | 14.378 | −0.35% | 1/6 |

The microbenchmark used real 128-row activations and weights, alternating gate/up samples from layers 0, 15, 32 and 63. Each CUDA Event interval covered 12 projections. The four entire output matrices were finite and bitwise equal. Only after these checks and an operator speedup did the harness run the whole-engine A/B. Two diagnostic requests had identical finite logits at all 20 sampled positions. All 14 recorded requests returned the same token IDs and verified 401 Prefill GEMMs, one capture, 19 replays, clean KV/GDN/Graph release and zero reference linear calls.

The host was downloading public weights and framework dependencies. The formal engine comparison is six same-process alternating pairs using one prompt and one GPU. Both first-token and complete-request latency improved in every pair. Steady Decode showed a small regression in this sample, with five of six pairs slower; this experiment changed Prefill only and does not isolate a cause for the Decode variation.

Run trial.py with the Prefill-16 source and packaged extensions plus the Prefill-18 binary directory on PYTHONPATH. Run analyze.py beside result.json to reproduce comparison.json. Production routing was unchanged. Validation covers the 128-row workload and original GPTQ+MSE checkpoint.
