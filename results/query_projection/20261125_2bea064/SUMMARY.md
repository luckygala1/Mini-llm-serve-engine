# Attention Q 投影单形状增量验收

Step 16 的节点明细显示，这 16 个 Q 投影 GEMV 在当时的基线上每个 token 合计 0.820 ms。Qwen 的 q_proj 将 query 和 gate 交错存储，形状为 N=12288、K=5120。我们按形状将这 16 个投影切至 group128_w4，在真实权重和现有引擎上验证能否获益。[历史归因](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/kernel_breakdown.csv)

两组均复用前一轮的 MLP 和 GDN 输入投影优化、两种归一化融合以及相同的 Decode Graph。运行时逐层对比分流：基线有 352 个四 warp 模块，候选有 368 个，全部 16 个变化的模块名见 engine.json。LM Head 始终使用 warp_reduce。历史节点时间不能直接换算成本轮增量。

## 完整引擎配对

同一固定 16-token prompt、20-token 生成。每次重新分配请求状态并捕获 Graph。测量第 3–20 个 token 的 engine.step，区间边界同步。正式计时与诊断独立，八轮交替 AB/BA。

| 轮次 | 基线 ms/token | 候选 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 18.019 | 17.659 | 1.0204 |
| 2 | 18.059 | 17.633 | 1.0242 |
| 3 | 18.222 | 17.596 | 1.0356 |
| 4 | 17.460 | 15.223 | 1.1469 |
| 5 | 17.459 | 17.046 | 1.0242 |
| 6 | 17.466 | 17.052 | 1.0243 |
| 7 | 17.421 | 17.029 | 1.0230 |
| 8 | 17.457 | 17.012 | 1.0262 |

中位 TPOT 为 17.463 和 17.049 ms/token，配对中位比 1.0243×，配对中位延迟降低 2.37%，候选更快 8/8 轮，比值范围 1.0204–1.1469。固定生成输出一致，所有请求正常释放，最大逐步 logit 绝对差为 0.224609。

## 固定上下文质量

Eager teacher forcing，固定 chunks 中的 20 段各取 64-token prompt，比较 32 个单步 Decode 位置。质量对照使用完全相同的上下文，报告的差异相对于上一步 INT4 实现。

| 域 | 首选 token 一致 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|
| wikitext2 | 504/512 | 0.0005163 | -0.001127 |
| code | 64/64 | 0.0002565 | -0.000556 |
| math | 64/64 | 0.0000420 | +0.002210 |
| 全部 | 632/640 | 0.0004429 | -0.000736 |

复现使用前一轮累计报告中的模型路径、Checkpoint、Prompt 和 chunks。将 benchmark/benchmark_mlp_w4_engine.py 的比较选项设为 --compare-query，benchmark/check_decode_quality.py 设为 --query-only。CLI 显式选择 --gemv-backend mlp_gdn_out_q_w4，同时启用两种已验证的归一化融合。

第 4 轮配对比 1.147×，明显高于其余七轮的 1.020–1.036×。报告保留全部轮次；现有计时没有定位该轮偏高的原因。结论仅覆盖单请求短上下文。
