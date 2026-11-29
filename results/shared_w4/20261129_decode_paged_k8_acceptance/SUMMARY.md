# RTX 5090 · K8 分页 Attention Graph 微基准

基线为 `9c289248a23154320e3c0707c691865c2e8fe60c` 的实验代码与原 K8 二进制。RTX 5090，驱动 610.57.04，PyTorch 2.13.0+cu132。此前查明原生 CUTLASS 的 BF16 MMA 收缩粒度和 Triton 不同，K8 原型复现了逐 key 原生 FP32 QK 分数，16 组的 BF16 最终输出剩一个元素有差异。[原型和首次验证](../20261129_decode_attention_numeric_stages/SUMMARY.md)

## 末端归一化

随机物理页、144 页容量、每页 16 token、24 个 Q 头、4 个 KV 头和 BF16 D=256。四组输入各跑八个长度，包含 key tile 和分页边界。以当前 V 四路路径为参考。

| 归一化对照 | BF16 输出差异 / 196,608 |
|---|---:|
| 原逐 tile 分母配合末 tile FMA | 2 |
| 替换快速 exp2 | 2 |
| 替换近似倒数 | 2 |
| 先更新最后一块累加值，再乘分母倒数 | **0** |

该对照证明了这 32 个样本的结果。真实 Q/K/V 和整机续文仍单独验收。

## Graph Replay 性能

单层，有效长度 2177，144 页容量，十轮 CUDA Event 配对，每轮各 100 次 Replay。两臂读同一份分页 KV，时延含旧路径 gather 或 K8 分段路径。不包含 KV 写入、Graph Capture 和模型。

| 配置 | 中位 GPU 时间 |
|---|---:|
| 当前四路 V 原生 SDPA | 129.72 µs |
| 原 K8 分段归一化 | 22.58 µs |

配对中位降幅 **82.59%**，10/10 更快。四个 Replay 输入可变、存储地址固定的验证均完成，其中一组有一个 BF16 元素差异。上表测量原 K8 归一化，先合并最后一块的变体将通过真实 Attention 快照单独测量。本次尚无 27B 稳态 TPOT 结论。

原始运行目录为 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-mma-recheck.6BUE0j`。已核对运行二进制与首次实验相同。真实模型验收驱动准备在本目录，沿用固定 Down 的 Mini 运行栈、三引擎对照的两档 Prompt 及两个独立 2048-token 窗口。正式时间仍取第 33–240 个 CPU 可见输出之间的稳态 Decode。

## 首次整机运行

在真实 27B 权重上完成 80 份逐层 Q/K/V 对照。采用先合并再归一化的 K8 路径，75 份逐位一致，剩余 5 份合计 6 个 BF16 元素不同。第 175 个输出前后的实际输入单层配对中位 **131.13 → 22.55 µs**，配对中位下降 **82.80%**，10/10 更快。

128-token 档的 256 个自由生成输出均与参考一致。紧接着正式计时的 Graph 复用断言失败。启用 finite 检查的诊断 Graph 与无检查计时 Graph 的缓存条件不同。本目录的验收驱动已增加各臂独立的无检查 Graph Capture 和预热。错误日志和未完成的原始报告分别保留在 `model_initial.log` 和 `model_initial_partial.json`。这次运行未形成整机 TPOT 样本。
