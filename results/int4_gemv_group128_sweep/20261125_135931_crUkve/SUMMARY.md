# RTX 5090 group128 block-size selection

Step 16's 32 traced Decode replays attributed 14.220 ms/token to 192 MLP gate/up/down GEMVs, 52.2% of the traced step. This motivates tuning those two shapes before the smaller GDN conv. [Profiling evidence](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/SUMMARY.md)

Token Rush keys GEMV tuning on N and K. Our kernel uses one output row per block, packed UINT4 g128 weights and a native FP32 output. We varied just the number of warps sharing the row. [Upstream implementation](https://github.com/zyhector/token-rush/blob/b592bc6d91f0ea925b6a0179cbe65d1362b96381/tokenrush/quant.py)

Measured commit 22ef392d452af6a8cde5b0be56a92c4d58244df0. The fresh worktree built all GEMV extensions. All 20 CUDA tests passed. CUDA Events timed 36-call graphs with nine weight copies, eight replays and five rotated-order rounds. All-row tolerance checks and eight CPU FP64 spot checks passed.

| Shape | warp_reduce µs | 128 threads µs | 256 threads µs | 512 threads µs | warp_reduce / 128 paired median |
|---|---:|---:|---:|---:|---:|
| gate/up | 71.232 | 41.063 | 45.262 | 55.182 | 1.735 |
| down | 65.753 | 40.160 | 41.177 | 42.859 | 1.640 |

Use the 128-thread candidate for an opt-in engine A/B at these shapes only. All five comparisons versus warp_reduce favored it on each shape. The JSON records the individual trials, FP32 errors, GPU, versions and exact binary hashes. This experiment measures synthetic single projections. Full engine latency requires a separate run.
