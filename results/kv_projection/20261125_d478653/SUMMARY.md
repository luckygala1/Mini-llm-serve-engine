# Attention K/V 投影单形状增量验收

Step 16 的节点明细显示，这 32 个 K/V 投影 GEMV 在当时的基线上每个 token 合计 0.249 ms。K/V 的输出宽度只有 1024，输入宽度为 5120。我们按形状将这 32 个投影切至 group128_w4，在真实权重和现有引擎上验证能否获益。[历史归因](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/kernel_breakdown.csv)

两组均复用前一轮的 MLP 和 GDN 输入投影优化、两种归一化融合以及相同的 Decode Graph。运行时逐层对比分流：基线有 368 个四 warp 模块，候选有 400 个，全部 32 个变化的模块名见 engine.json。LM Head 始终使用 warp_reduce。历史节点时间不能直接换算成本轮增量。

## 完整引擎配对

同一固定 16-token prompt、20-token 生成。每次重新分配请求状态并捕获 Graph。测量第 3–20 个 token 的 engine.step，区间边界同步。正式计时与诊断独立，八轮交替 AB/BA。

| 轮次 | 基线 ms/token | 候选 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 17.592 | 17.456 | 1.0078 |
| 2 | 17.633 | 17.506 | 1.0073 |
| 3 | 17.616 | 16.003 | 1.1008 |
| 4 | 16.405 | 15.663 | 1.0474 |
| 5 | 16.422 | 16.299 | 1.0076 |
| 6 | 16.443 | 16.298 | 1.0089 |
| 7 | 16.452 | 16.321 | 1.0080 |
| 8 | 16.757 | 15.111 | 1.1089 |

中位 TPOT 为 16.604 和 16.298 ms/token，配对中位比 1.0085×，配对中位延迟降低 0.84%，候选更快 8/8 轮，比值范围 1.0073–1.1089。固定生成输出一致，所有请求正常释放，最大逐步 logit 绝对差为 0.199219。

## 固定上下文质量

Eager teacher forcing，固定 chunks 中的 20 段各取 64-token prompt，比较 32 个单步 Decode 位置。质量对照使用完全相同的上下文，报告的差异相对于上一步 INT4 实现。

| 域 | 首选 token 一致 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|
| wikitext2 | 503/512 | 0.0005173 | +0.001072 |
| code | 64/64 | 0.0003215 | -0.001347 |
| math | 64/64 | 0.0000433 | -0.002032 |
| 全部 | 631/640 | 0.0004503 | +0.000520 |

复现使用前一轮累计报告中的模型路径、Checkpoint、Prompt 和 chunks。将 benchmark/benchmark_mlp_w4_engine.py 的比较选项设为 --compare-kv，benchmark/check_decode_quality.py 设为 --kv-only。CLI 显式选择 --gemv-backend decoder_w4，同时启用两种已验证的归一化融合。

实测提交 d478653a51ec09439afb15842a186874c3450de9。硬件 NVIDIA GeForce RTX 5090，PyTorch 2.13.0+cu132，CUDA 13.2。Checkpoint index SHA256 为 11b031f8ca1654b9e93a89bcafa7ff56beffd6937293898b8984af5561fdd5b7。

八轮配对方向一致，但其中两轮的比值明显高于中位数。固定 prompt 与短上下文范围限定了此结论；泛化到长上下文或生产流量仍需单独测量。
