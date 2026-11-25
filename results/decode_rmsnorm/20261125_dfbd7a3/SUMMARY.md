# Decode RMSNorm on RTX 5090

Step 16 attributed 1.448 ms/token to decoder norm and residual operations combined. The model uses two ordinary 5120-wide norms per layer and one final norm. Following Token Rush’s fusion approach, this opt-in Triton kernel combines the FP32 square, reduction, reciprocal square root, scaling by (1 + weight), and output cast. The residual add, GDN gated norm, attention head norm and multi-token prefill retain their existing implementation. The trace figure is a group total, not the potential saving of RMSNorm alone. [Trace and attribution](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/SUMMARY.md)

The paired experiment held mlp_w4, the 27B checkpoint, graph_paged attention and fixed 16-token input constant. One process loaded the model once. Each request generated 20 tokens. Timing covers engine steps 3–20 between synchronized boundaries, excluding prefill, capture, warmup and diagnostic logit readbacks. See report.json for environment, SHA, input, all trials and diagnostics.

| 配对轮 | mlp_w4 ms/token | 加融合归一化 ms/token | 配对比 |
| --- | ---: | ---: | ---: |
| 1 | 21.196 | 19.961 | 1.0619 |
| 2 | 20.358 | 19.917 | 1.0222 |
| 3 | 21.067 | 20.257 | 1.0400 |
| 4 | 21.462 | 20.262 | 1.0592 |
| 5 | 21.509 | 20.291 | 1.0600 |

Median TPOT 21.196 to 20.257 ms/token. All five pairs favored fusion. Median paired speedup 1.0592×, paired latency reduction 5.59%. A separate CUDA Graph test compared replay against eager outputs for random, zero and scaled inputs. Both engine modes emitted identical token IDs and released request resources. Per-position logits were finite; maximum absolute difference 0.25, maximum relative L2 0.014816. Retain opt-in status while evaluating other contexts.

Reproduce with the previous MLP engine A/B command and add `--compare-norm`. The smoke CLI accepts `--fused-decode-norm` alongside `--gemv-backend mlp_w4`.
