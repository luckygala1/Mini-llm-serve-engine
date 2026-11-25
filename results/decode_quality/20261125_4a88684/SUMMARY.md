# 固定上下文下的 Decode 分布变化

固定的 20-token 生成序列在上一轮全部一致，但最大 logit 差达到 0.25。为判断是否存在其他上下文上的首选 token 分歧，本实验在同一 RTX 5090 上只加载一次 INT4 模型，以相同数据和 checkpoint 顺序测试三种路径。

从固定 SHA256 的 chunks.npz 取 WikiText-2、代码与数学各前两行；每行前 64 token 做 prefill，此后强制喂入同一真实 token 序列，比较 16 个单 token Decode 输出。全程 Eager，复用引擎的 graph_paged Attention 和状态管理。采样器仅记录 logits 和提供已知的下个 token，每个请求结束检查 KV / GDN 释放。数据覆盖 96 个位置，时间不作为性能测量。

| 对照 | 域 | 相同 top-1 | 平均 KL（参考‖候选） | Δ真实 token NLL（nats） |
|---|---|---:|---:|---:|
| mlp_vs_base | wikitext2 | 32/32 | 0.0004871 | -0.007854 |
| mlp_vs_base | code | 32/32 | 0.0003237 | +0.005030 |
| mlp_vs_base | math | 32/32 | 0.0000875 | -0.000506 |
| mlp_vs_base | 全部 | 96/96 | 0.0002994 | -0.001110 |
| norm_vs_mlp | wikitext2 | 32/32 | 0.0005783 | +0.004823 |
| norm_vs_mlp | code | 32/32 | 0.0002829 | +0.006357 |
| norm_vs_mlp | math | 32/32 | 0.0000688 | -0.002720 |
| norm_vs_mlp | 全部 | 96/96 | 0.0003100 | +0.002820 |
| combined_vs_base | wikitext2 | 32/32 | 0.0004487 | -0.003032 |
| combined_vs_base | code | 32/32 | 0.0002670 | +0.011386 |
| combined_vs_base | math | 32/32 | 0.0000463 | -0.003226 |
| combined_vs_base | 全部 | 96/96 | 0.0002540 | +0.001710 |

base 指全部单行 GEMV 使用 warp_reduce；mlp 指只将两种已测 MLP 形状切换至四 warp；norm 指在 mlp 基础上再启用单行融合 RMSNorm。KL 和真实下一 token 的负对数似然差分别刻画分布偏移和目标 token 概率变化。这里只能衡量相对于既有 INT4 引擎的变化，无法外推为 BF16 模型质量、完整数据集 PPL、长上下文或自由生成准确率。完整记录包括每个位置的指标、索引、输入数据及 checkpoint 指纹。两种候选保留显式选择。
