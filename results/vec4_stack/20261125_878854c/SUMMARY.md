# 原始 INT4 与当前完整 Decode 栈的直接对照

RTX 5090，2.13.0+cu132，CUDA 13.2。实测 878854c563da32ceb48c7860fe9b3ab1affdeb9e。原始基线为 401 个基础 INT4 GEMV 和原归一化。候选同时开启已验收的两种归一化融合。候选路由 192 个 vec4、208 个普通 W4、1 个 warp_reduce。两组复用相同的 BN32 Prefill、权重、输入和 Graph 配置，gate/up 后处理融合均关闭。

固定 16-token prompt、每次生成 20 token，剔除 Prefill 与第一次 Decode 捕获后计时剩余 18 次 engine.step。同步位于区间边界，诊断在正式配对外进行。每次请求 1 Capture、19 Replay、1 Prefill eager，全部请求均回收。

固定生成的全部 token ID 相同，20 步 logits 均有限，最大绝对差 0.1875。

| 轮次 | 原始 INT4 ms/token | 完整候选 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 26.720 | 15.762 | 1.6952 |
| 2 | 27.773 | 15.754 | 1.7629 |
| 3 | 27.829 | 15.828 | 1.7582 |
| 4 | 27.340 | 15.892 | 1.7204 |
| 5 | 27.272 | 15.753 | 1.7312 |
| 6 | 27.860 | 15.779 | 1.7656 |
| 7 | 27.862 | 15.680 | 1.7769 |
| 8 | 27.853 | 15.021 | 1.8542 |

完整引擎中位 TPOT 27.801 → 15.758 ms/token，配对中位比 1.7606×，配对中位延迟降低 43.20%，8/8 轮更快。

| 固定上下文 | 首选一致 | 最大绝对差 | 平均 KL | 平均 ΔNLL (nats) |
|---|---:|---:|---:|---:|
| wikitext2 | 506/512 | 1.38281 | 0.0005249 | -0.000176 |
| code | 64/64 | 0.90625 | 0.0003394 | +0.002348 |
| math | 64/64 | 0.390625 | 0.0000786 | -0.000006 |
| 全部 | 634/640 | 1.38281 | 0.0004617 | +0.000094 |

质量对照在独立 Eager teacher forcing 中运行。每段固定前缀 64 token，再比较 32 个相同上下文的预测。样本仅限这 20 段；短 prompt 的引擎速度与更长上下文需分别验证。

复现入口：benchmark/benchmark_mlp_w4_engine.py --cumulative-vec4 与 benchmark/check_decode_quality.py --cumulative-vec4。真实 CLI 用 --gemv-backend decoder_mlp_vec4，配合 --fused-decode-norm 和 --fused-gdn-norm。

## 可追溯的决策记录

- [早期累计验收及 MLP、RMSNorm、GDN 的依据](../../decode_stack/20261125_e0c4923/SUMMARY.md)
- [64 个输出投影](../../output_projections/20261125_5d57f3d/SUMMARY.md)
- [16 个 Q 投影](../../query_projection/20261125_2bea064/SUMMARY.md)
- [32 个 K/V 投影](../../kv_projection/20261125_d478653/SUMMARY.md)
- [最新节点归因与 MLP 优先级](../../decoder_w4_profile/20261125_534cc0e/SUMMARY.md)
- [完整引擎未确认收益的 gate/up 后处理融合](../../gate_up_engine/20261125_c785675/SUMMARY.md)
- [每 warp 一行的负结果](../../gemv_warp_row/20261125_6bbeea2/SUMMARY.md)
- [连续向量读取的单算子检查](../../gemv_vec4/20261125_c8e32f6/SUMMARY.md)
- [down 向量读取的增量](../../down_vec4_engine/20261125_8de2dc6/SUMMARY.md)
- [gate/up 向量读取的两次进程对照](../../mlp_vec4_engine/20261125_a95bde0/SUMMARY.md)

按两组中位 TPOT 换算，稳态单请求速度为 35.97 与 63.46 token/s。分步报告各自的增量不可直接相乘。本轮没有测量长上下文、多请求、训练精度或相对未量化模型的质量。
