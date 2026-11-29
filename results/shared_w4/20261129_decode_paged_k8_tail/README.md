# K8 分页 Attention 的首处误差定位

同权重 27B 长档的 K8 路径在第 131 个输出首次产生 logits 差异。该步有效 KV 长度为 2178，位于最后一个 128-key tile 内。此前 80 份逐层样本的差异也都发生在最后一块已有活动 key 时。[整机 A/B](../20261129_decode_paged_k8_acceptance/SUMMARY.md)

本目录的实验在同一台 RTX 5090 上加载一份模型。它从原生 Graph Replay 采样 #127–137 及后续选定位置的实际 Q/K/V 与物理页。比较末 tile 归一化次序、之前 tile 的 FMA 和 exp2 实现。对于有差异的样本，独立还原原生 FP32 QK 分数，并在首个样本依次保留单块 V 观察差异来自哪个阶段。

固定续文的每个分支使用独立缓存。参考分支全程使用当前 SDPA。K8 分支分别覆盖全程、第 131 个输出之前和仅第 131 个输出，后两者在 GPU Graph 内选择输出。先保留逐层样本全部逐位一致的候选，再用固定续文确认。诊断的两路计算与常规 TPOT 跑法分开。

执行 `bash run_gpu.sh BASELINE_GPU_DIRECTORY EXPERIMENT_OUTPUT_DIRECTORY MODEL_DIRECTORY`。脚本复用固定 Down 对照使用的 GPU 工作区、K8 二进制和已校验的运行栈。结果包括 `tail.json`、运行日志和来源哈希。
