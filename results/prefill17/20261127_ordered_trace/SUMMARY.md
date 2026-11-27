# Prefill-17 · Re-profile the packaged ordered Prefill path

This diagnostic traces one warmed request with 128 fixed input IDs and one output ID. It uses the Prefill-16 standard ordered route, the 16-row LM Head tile and the original 401-linear checkpoint. Model loading, preparation and a separate warmup request precede cudaProfilerStart. The measured request ends after device synchronization. NVTX hooks mark each module's launch range. analyze.py joins GPU kernel correlation IDs to CUDA runtime launches on the range-owning CPU thread and validates the grid, ordered/original implementation, and one-to-one module coverage. Token IDs matched the warmup.

| GPU kernel family | Actual calls | Summed GPU ms | Share of summed kernel time |
|---|---:|---:|---:|
| MLP down | 64 | 241.134 | 25.37% |
| MLP gate | 64 | 194.682 | 20.49% |
| MLP up | 64 | 194.581 | 20.48% |
| GDN QKV | 48 | 91.534 | 9.63% |
| GDN output | 48 | 64.085 | 6.74% |
| GDN z | 48 | 58.916 | 6.20% |
| Attention Q/O/K/V projections | 64 | 87.419 | 9.20% |
| LM Head | 1 | 6.601 | 0.69% |
| All other kernels | 4315 | 11.368 | 1.20% |

There were 4716 kernels on one GPU stream. Kernel intervals covered 950.320 ms in a 977.013 ms first-to-last-kernel span, including 26.693 ms of gaps between kernels. These are profiled times with instrumentation. The comparable uninstrumented request timings are in Prefill-16.

The three MLP roles account for 66.34% of summed GPU kernel time. MLP down is the largest single role, with N=5120, K=17408. An immediate hypothesis is that increasing BM from 16 to 32 for 128 prompt rows could reduce repeated weight tile loading and dequantization by halving the row-grid dimension. This also increases per-block shared memory and the number of accumulators per thread. The timeline establishes the opportunity size; it does not measure DRAM traffic, occupancy or the cause of stalls.

Nsight Systems 2025.6.3 on RTX 5090. Reproduce with nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o trace PYTHON -u collect_trace.py. Export trace.sqlite, then run analyze.py. Raw binaries remain in /tmp/prefill10job-XYUF/corrected/official/prefill17 on the experiment host. Their hashes, complete extracted kernel timeline and module manifest are archived here.
