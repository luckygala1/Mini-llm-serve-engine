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

## 修正版整机复验

复验代码为 `ae76954ab00b4e34873fd25f9f1f8d6235c47274`。两臂使用同一台 RTX 5090、同一份已校验的 27B AWQ、相同 Prefill 权重和路由。独立的缓存池与 Graph 预热后做 AB/BA 配对。正式请求为单请求贪心、单步回读、256 个输出。计时只取 #33–#240 的 207 个 CPU 可见 Decode 间隔。每个正式请求 255 Replay、1 Reuse、0 Capture。Eager 仅来自 Prefill，INT4 Reference 和丢弃 token 均为零，请求结束后资源回收检查通过。

| 固定 Prompt | 参考 TPOT | 修正版 TPOT | 配对中位降幅 | 修正版更快 |
|---|---:|---:|---:|---:|
| 128 token | 12.4387 ms | 12.4358 ms | −0.032% | 1/4 |
| 2048 token | 14.2115 ms | **12.5227 ms** | **11.89%** | **4/4** |

2048 档为 **79.86 tok/s**。128 档两臂都使用现有变长 SDPA。修正版用真实第 #175 个输出的同一层 Q/K/V 测得 **131.23 → 22.55 µs**，配对中位下降 **82.81%**，10/10 更快。单层测量与整机 TPOT 分开。

| 输入 | 自由生成 ID 匹配 | 固定续文 logits 逐位匹配 |
|---|---:|---:|
| 固定 128 | 256/256 | 255/255 |
| 固定 2048 | 256/256 | 255/255 |
| 独立 2048，WikiText row 0 offset 0 | 128/128 | 127/127 |
| 独立 2048，WikiText row 2 offset 1024 | 128/128 | 127/127 |

四组共 768 个自由生成 ID、764 步固定续文 logits 全部匹配。复验的 80 份真实层输出逐位一致，补充前面的 288 份首处差异定位样本。所有 logits 有限，逐步最大绝对误差为零。

历史同权重、同 RTX 5090、同固定长输入和同计时窗口的 vLLM 0.34.0 为 12.9109 ms，SGLang 0.5.23 为 11.2187 ms。本轮比历史 vLLM 低 3.01%，离历史 SGLang 仍有 11.62% 的 TPOT 差距。本轮只重跑 Mini 的内部配对。SGLang 历史三轮中仅一轮完整续文与 Mini 一致，该轮为 11.2203 ms。[历史三引擎测量](../20261129_decode_same_batch/SUMMARY.md)

正式复验保存于 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-k8-exact-20261129-ae76954`。原始时间戳和每步数值在 `model.json`，复算在 `model_verified.json`。下一阶段接入常规入口并复测三个引擎，再用刷新后的时间线选择下一项热点。
