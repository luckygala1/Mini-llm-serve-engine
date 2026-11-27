# Prefill-16 · Packaged ordered GEMM, cumulative engine A/B

Prefill-09 through Prefill-15 identified six repeatable multi-row projection roles where the ordered BN32 kernel could reuse a dequantized weight across two row accumulators while preserving each output's accumulation order. This trial builds the archived candidate as mini_llm.ops._int4_ordered_bn32 with setup_int4.py and exercises standard model loading and forward dispatch. The original AdaSprint sources and default backend remain available. Select ordered_prefill through the hybrid factory or run_hybrid.py --gemm-backend ordered_prefill.

The candidate selected 192 MLP and 144 GDN modules by role, g128 and exact dimensions. The other 65 quantized modules used original BN32. Both arms used the same tail-tile head, stacked gate/up Decode, norms, GDN convolution, weights and Graph configuration. The baseline used original BN32 for all 401 GEMMs. The model was loaded once and backend assignments changed between requests, outside timing. Per-module GEMM counter deltas were exactly one for every Prefill and zero model reference linear calls were observed.

| RTX 5090, 128 input and 20 output IDs | Original median ms | Ordered median ms | Median paired latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| First token | 1168.991 | 960.224 | 17.74% | 6/6 |
| Complete request | 1563.008 | 1342.850 | 13.75% | 6/6 |
| Steady decode TPOT | 14.369 | 14.388 | 0.03% | 4/6 |

The six alternating AB/BA pairs use CPU-visible first-token delivery and device-synchronized completion. Two separate diagnostic requests had finite and bitwise-identical logits across all 20 sampled positions. All 14 recorded requests returned identical IDs, had one capture, 19 replays and one eager Prefill, and released KV/GDN/Graph resources. Host downloads continued during the experiment. Decode timing varied slightly across pairs.

Build with TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 python setup_int4.py --ordered-bn32-only build_ext --inplace. The build and source/binary digests are archived in build.log and run.log. The trial also requires the existing CUDA extensions for the baseline and Decode path. Run trial.py with the checkout src on PYTHONPATH in a fresh directory and then analyze.py beside result.json. Local CPU validation passed 16 loader and engine tests. Positive and negative role/shape/group routing checks passed separately.

This cumulative result uses the original 401-linear GPTQ+MSE checkpoint. It does not measure the distinct 496-linear public checkpoint used by the vLLM/SGLang comparison. The shared loader supports an explicitly labeled ordered run with separate output.
