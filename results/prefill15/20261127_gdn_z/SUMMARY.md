# Prefill-15 · GDN gate input projection

The archived Gemv-08 Prefill trace contained 48 BN32 kernels with grid (192,8), totaling 73.150 ms. Their output width and launch order match GDN in_proj_z. The original checkpoint has 48 such projections of shape N=6144, K=5120. This A/B changes only the implementation of these multi-row projections. Both arms use Prefill-14 tail-tile sampling, ordered MLP gate/up/down, GDN QKV and output GEMMs, and identical Decode routes.

| Measurement | Existing BN32 median ms | Ordered BN32 median ms | Median paired latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| GDN z projection | 1.518 | 1.230 | 18.97% | 8/8 |
| First token | 988.585 | 974.430 | 1.43% | 5/6 |
| Complete request | 1369.385 | 1360.619 | 0.88% | 4/6 |
| Steady Decode TPOT | 14.487 | 14.500 | −0.05% | 1/6 |

The operator comparison used 128 real input rows and four real weights (GDN indices 0, 15, 31, 47). Each CUDA Event interval measured 12 calls, with alternating arm order. All four full output tensors matched bitwise and were finite. The operator median difference across 48 invocations predicts roughly 14 ms of saved Prefill projection time. The observed median first-token difference was also about 14 ms. Complete-request timing was less consistent across the six pairs.

The original 401-linear GPTQ+MSE model was loaded once on RTX 5090, PyTorch 2.13.0+cu132. The engine uses the integrated Prefill-14 runner (the original runtime checkout SHA and ordered extension hash appear in run.log). With a fixed 128-token prompt and 20 greedy outputs, all 14 recorded requests sampled identical IDs, had 48 QKV, 48 output and 48 z Prefill calls, zero reference linear fallbacks and clean release. The 20 diagnostic sampled-position logits matched bitwise and were finite. The other requests comprise six alternating AB/BA pairs. Public checkpoint and framework downloads were active on the host. These results describe the historical GPTQ+MSE workload, with no measured evidence here of a Decode speedup or a relative advantage over another engine.

To reproduce, use the Prefill-14 integrated source, its extension paths and the model paths in trial.py. Run trial.py in a fresh directory and run analyze.py beside result.json. This candidate route is confined to the experiment.
