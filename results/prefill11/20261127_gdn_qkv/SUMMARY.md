# Prefill-11 · GDN QKV projection on RTX 5090

The archived 128-token Prefill trace counted 48 grid-(320,8) baseline BN32 launches totaling 113.600 ms. Model inspection maps these to GDN in_proj_qkv, N=10240 and K=5120. Each full-model request in this experiment independently counted 48 multi-token calls on those modules. This made reuse of the existing ordered BN32 implementation a testable single-variable change.

Both arms use the Prefill-10 ordered MLP gate/up and down kernels. Only the 48 GDN QKV Prefill projections switch from BN32 to ordered BN32. Both use the same underlying quantized weights, single-token Decode route and one graph warmup. Model and code follow Prefill-10: original 401-linear GPTQ+MSE g128 checkpoint, fixed 16 token IDs repeated eight times, single request, 20 output tokens, runtime source f24c92912f98da739562fd6bf1833ddad483da29 and PyTorch 2.13.0+cu132. run.log records the GPU and the reused extension binary digest. No new CUDA build was needed.

| Measurement | Baseline median, ms | Candidate median, ms | Median paired latency reduction | Candidate faster |
| --- | ---: | ---: | ---: | ---: |
| Single projection, CUDA Event | 2.359 | 1.910 | 19.04% | 8/8 |
| First token, engine request | 1054.663 | 1036.896 | 1.77% | 6/6 |
| Complete 20-token request | 1462.958 | 1463.064 | 0.98% | 4/6 |
| Steady decode TPOT | 14.390 | 14.401 | -0.11% | 2/6 |

The microbenchmark rotates four actual layer activations and weights, with 12 calls per event interval. Across all four, BF16 outputs were finite and bitwise equal. The two diagnostic requests produced finite, bitwise-equal logits at each of 20 steps. All 14 recorded requests generated identical token IDs. Each had one capture, 19 replays, one eager Prefill, zero reference linear calls, and successful KV/GDN/session release. The causal convolution fallback message in run.log concerns a separate operator and applies to both arms.

Formal measurements alternated arm order over six pairs in one loaded process. Percentages are the median of per-pair reductions. CPU background downloads and package installation were active. There were no competing compute processes at launch. On this prompt the first-token improvement repeated across all pairs. The full-request independent medians are effectively tied and two pairs regressed. The run supports a Prefill latency improvement, with no established steady Decode or cross-engine gain.

Reproduce with trial.py in a fresh empty directory using the runtime repository src, benchmark and root directories on PYTHONPATH alongside the directory containing prefill09_ordered.so. Run analyze.py in the result directory to recompute the paired statistics.
