# Prefill-21 · Validate integrated SM120 MLP row-tile dispatch

Prefill-20 measured finite, bitwise-identical MLP outputs and a BM32 win on both measured shapes at every integer length from 49 through 128. The new optional ordered_prefill_tiled backend selects BM32 within those inclusive bounds on SM120. The other multi-row MLP inputs retain ordered BM16, as do the 144 previously validated GDN projections. Single-row execution retains GEMV. The original ordered_prefill remains a fixed-BM16 baseline. The same extension exports both template instantiations. Build with setup_int4.py --ordered-bn32-only build_ext --inplace and select --gemm-backend ordered_prefill_tiled. Base CUDA extensions must already be available.

One real 401-linear GPTQ+MSE model was loaded on RTX 5090. The two arms shared tail-tile LM head, stacked gate/up Decode and the identical graph setup. Prompts use the fixed 16 IDs repeated and truncated to each length. Each length had two diagnostic requests and six alternating measured pairs with 20 output IDs. Per-module deltas confirmed all 401 GEMMs. Diagnostics counted the actual extension selections: at 48 rows the candidate requested zero BM32 kernels, and at 49 and 128 rows it requested 192. All 60 sampled-position logits comparisons were finite and bitwise equal. Token IDs agreed within each prompt length across all 42 requests. The harness verified zero reference linear calls, one capture and 19 replays per request, and KV/GDN/graph release.

| Input rows | BM16 TTFT ms | Routed TTFT ms | Paired TTFT reduction / wins | BM16 request ms | Routed request ms | Paired request reduction / wins |
|---:|---:|---:|---:|---:|---:|---:|
|48|416.232|418.252|−0.11% / 2 of 6|841.567|830.305|0.41% / 3 of 6|
|49|511.098|481.785|6.26% / 6 of 6|898.935|881.609|1.09% / 3 of 6|
|128|959.017|799.163|16.65% / 6 of 6|1339.474|1191.446|11.77% / 6 of 6|

Times are arm medians. Percentages are medians of per-pair reductions, so they can differ from ratios of arm medians. At 48 rows both arms used identical GEMMs. At 49 rows first-token latency improved consistently, while whole-request timing varied across pairs. At 128 rows both measurements improved in all pairs. Absolute median paired steady Decode TPOT changes were at most 0.04%. These measurements are from a single model, GPU and request stream, with dependencies and weights downloading on the host.

Run trial.py from a fresh directory with the new checkout src on PYTHONPATH and the packaged extensions. Run analyze.py next to result.json. Sixteen local CPU loader/engine tests and the focused row-boundary selection test passed. The build log and run log identify the actual SM120 compilation and source/binary digests. The public W4 backend uses a separate model layout and requires a separate measurement.
