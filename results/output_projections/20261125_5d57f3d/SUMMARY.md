# 6144 列输出投影的单形状增量验收

Step 16 的节点明细显示，这 64 个输出投影 GEMV 在当时的基线上每个 token 合计 1.665 ms。48 个 GDN out_proj 和 16 个 Attention o_proj 都是 N=5120、K=6144。我们按形状将这 64 个投影切至 group128_w4，在真实权重和现有引擎上验证能否获益。[历史归因](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/kernel_breakdown.csv)

两组均复用前一轮的 MLP 和 GDN 输入投影优化、两种归一化融合以及相同的 Decode Graph。运行时逐层对比分流：基线有 288 个四 warp 模块，候选有 352 个，全部 64 个变化的模块名见 engine.json。LM Head 始终使用 warp_reduce。历史节点时间不能直接换算成本轮增量。

## 完整引擎配对

同一固定 16-token prompt、20-token 生成。每次重新分配请求状态并捕获 Graph。测量第 3–20 个 token 的 engine.step，区间边界同步。正式计时与诊断独立，八轮交替 AB/BA。

| 轮次 | 基线 ms/token | 候选 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 17.676 | 16.886 | 1.0468 |
| 2 | 17.624 | 16.825 | 1.0475 |
| 3 | 17.605 | 16.795 | 1.0483 |
| 4 | 17.630 | 16.791 | 1.0500 |
| 5 | 17.624 | 16.810 | 1.0484 |
| 6 | 17.843 | 15.650 | 1.1401 |
| 7 | 17.846 | 17.046 | 1.0469 |
| 8 | 17.839 | 17.029 | 1.0475 |

中位 TPOT 为 17.653 和 16.818 ms/token，配对中位比 1.0479×，配对中位延迟降低 4.57%，候选更快 8/8 轮，比值范围 1.0468–1.1401。固定生成输出一致，所有请求正常释放，最大逐步 logit 绝对差为 0.187500。

## 固定上下文质量

Eager teacher forcing，固定 chunks 中的 20 段各取 64-token prompt，比较 32 个单步 Decode 位置。质量对照使用完全相同的上下文，报告的差异相对于上一步 INT4 实现。

| 域 | 首选 token 一致 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|
| wikitext2 | 506/512 | 0.0005488 | +0.002981 |
| code | 64/64 | 0.0002461 | -0.000906 |
| math | 64/64 | 0.0001038 | -0.000453 |
| 全部 | 634/640 | 0.0004740 | +0.002249 |

复现使用前一轮累计报告中的模型路径、Checkpoint、Prompt 和 chunks。将 benchmark/benchmark_mlp_w4_engine.py 的比较选项设为 --compare-outputs，benchmark/check_decode_quality.py 设为 --outputs-only。CLI 显式选择 --gemv-backend mlp_gdn_out_w4，同时启用两种已验证的归一化融合。
