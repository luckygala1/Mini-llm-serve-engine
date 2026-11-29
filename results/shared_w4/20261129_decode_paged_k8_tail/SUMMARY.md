# RTX 5090 · 修正 K8 Paged Attention 尾块舍入

定位版本 `50526deec3e1eb63402f8a83f6fa0975f22124bc` 在 RTX 5090、SM120、PyTorch 2.13.0+cu132 上复用固定 Down 与 K8 二进制。模型权重和 Prompt 使用先前同一 27B AWQ 对照。K8 的旧归一化曾在固定 2048-token 输入的第 131 个输出开始出现差异。[原 K8 整机实验](../20261129_decode_paged_k8_acceptance/SUMMARY.md)

## 层内定位

从原生 Graph 抽取 18 个输出位置、每次 16 层，共 288 份真实 Q/K/V 和对应的物理分页。参考和候选读取相同状态。首处逐层差异位于输出 #131、有效 KV 长度 2178、Attention 缓存槽 13，从 0 编号。六份有差异样本的 K8 FP32 QK 分数与逐 key 还原的原生分数逐位一致。首处差异进一步逐块隔离 V，18 个单块对照均逐位一致，支持差异发生在跨块合并。单块隔离不用于性能测量。

| 递推方式 | 逐位相同样本 | 不同 BF16 元素 |
|---|---:|---:|
| 所有块 FMA，最后统一归一化 | 276 / 288 | 13 |
| 前块拆分乘加，最后块按原生归一化 | 279 / 288 | 9 |
| **前块 FMA，最后块按原生归一化** | **288 / 288** | **0** |
| 前块 FMA，最后块按原生归一化，快速 exp2 | 288 / 288 | 0 |

选用保留原 exp2 的版本。前面的块通过 `fma(scale, carry, new)` 递推，最后一块采用 `fma(inv_denom, new, (inv_denom * scale) * carry)`，以 BF16 写回。该对照基于实际输出，不假定所有 CUTLASS 编译版本会有相同指令分配。[固定 PyTorch 版本末端运算](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/epilogue/epilogue_rescale_output.h#L128-L146)

## 固定续文

| GPU Graph 路径 | 逐位相同的 Decode logits | 首处差异 |
|---|---:|---:|
| 旧 K8 全程 | 129 / 255 | #131 |
| 旧 K8 只在 #131 之前 | 131 / 131 | 无 |
| 旧 K8 只在 #131 | 129 / 131 | #131 |
| **新 K8 全程** | **255 / 255** | **无** |

仅在 #131 切换就复现差异。当步的 Argmax 保持一致，旧 K8 只在当步产生的状态差异延续到后续一拍。诊断路径在同一 Graph 中由 GPU 长度选择原生或 K8 输出，并独立创建每组 KV/GDN 缓存。数据均通过模型、输入、CUDA 路由、有限值和资源释放检查。

尾块诊断的原始目录为 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-k8-tail-20261129-50526de`。本目录包含完整原始数据、核对脚本、运行日志和源码哈希。后续整机复验使用 `run_exact_gpu.sh`，测量固定 128 / 2048 的 CPU 可见稳态 Decode，并复验两个独立 2048 输入。
