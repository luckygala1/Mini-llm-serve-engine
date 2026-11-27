# Prefill-13 · Sample the prompt tail with a smaller LM Head GEMM

The eager model projects every hidden row into the vocabulary. LLMEngine then selects only the completed prompt tail for sampling. For one completed 128-token prompt, the candidate projects the final 16 normalized hidden rows and remaps the sampling index from 127 to 15. The 16-row tile preserves the existing BN32 multi-row GEMM and its BF16 arithmetic. The earlier attention, GDN, final norm and Decode paths receive the same inputs. This harness exercises only the single-request, single-chunk case. Production and full-logit callers retain the original behavior.

Both arms include the ordered MLP, GDN QKV and GDN output projections from Prefill-12. The RTX 5090 was idle before loading one copy of the original 401-linear checkpoint. Runtime source f24c92912f98da739562fd6bf1833ddad483da29. The raw report records PyTorch, prompt IDs and checkpoint index hash. The ordered extension digest is in run.log. The fixed 16 IDs are repeated eight times and each request generates 20 greedy tokens. Host-side public weight downloads and dependency setup were underway.

| Metric | Full-head median ms | Tail-tile median ms | Median paired latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| LM Head, CUDA Events | 51.240 | 6.643 | 87.04% | 8/8 |
| First token | 1017.445 | 972.973 | 4.39% | 6/6 |
| Complete request | 1400.335 | 1353.114 | 3.57% | 5/6 |
| Steady decode TPOT | 14.355 | 14.365 | −0.01% | 3/6 |

Eight alternating operator pairs reused the same real 128-row activation and measured three calls per event interval. The output of the 16-row projection matched the corresponding 16 full-projection rows bitwise. Both diagnostic requests had finite, bitwise-identical sampled-position logits on every step. All 14 recorded requests matched token IDs, released KV/GDN/graph state and had zero reference linear calls. First-token timing includes sampling and host readback. Six measured request pairs alternated arm order, after separate diagnostic requests. Stable Decode benefit was not observed.

Run trial.py in a fresh writable directory with the same runtime, extension and Python path as Prefill-12. Run analyze.py beside result.json to reproduce comparison.json. General batch, partial chunk, external-engine and full-position-logit workloads were outside this measurement.
