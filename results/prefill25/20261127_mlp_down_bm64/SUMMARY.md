# Prefill-25 · MLP down 的 BM64 配对实验

Prefill-24 的 128-token 时间线上，64 个 MLP down GEMM 累计 170.51 ms，占 GPU kernel 时间的 21.59%。本轮在同一 RTX 5090、同一模型进程内仅更换这 64 个投影的多行 Prefill Kernel。基线沿用 Prefill-21 的 tiled 路由及 tail-tile LM head。候选把行 tile 从 32 改为 64，保持 BN=32、BK=128、256 线程、解量化与 FP32 累加顺序相同。128 行对应的行方向 block 数从 4 降为 2。减少权重重复加载是实验假设，实际 DRAM 访问量未采集。

| 指标 | BM32 中位数 ms | BM64 中位数 ms | 配对延迟变化 | BM64 更快 |
|---|---:|---:|---:|---:|
| 单个 MLP down GEMM | 2.669 | 2.200 | 降低 17.59% | 8/8 |
| 首 Token | 798.704 | 778.138 | 降低 2.58% | 6/6 |
| 完整请求 | 1178.954 | 1158.509 | 降低 1.75% | 6/6 |
| 稳态 Decode TPOT | 14.359 | 14.349 | 降低 0.07% | 4/6 |

四组实际激活和权重来自层 0、15、32、63，尺寸为 T=128、N=5120、K=17408。两种输出全部有限且逐位一致。每个 CUDA Event 区间执行 12 次投影，8 对交替顺序。通过算子门槛后，使用原 401-linear GPTQ+MSE g128 checkpoint，同一 16-token Prompt 重复八次，生成 20 个 Token。两个诊断请求的全部 20 步 logits 有限且逐位相同。六对正式请求交替顺序，14 个请求的 Token IDs 均一致。每次 401 个 Prefill GEMM、1 Capture、19 Replay、1 次正常 Prefill Eager，检查通过的项目包括零 Reference Linear 和 KV/GDN/Graph Session 释放。稳态 TPOT 排除了首次 Decode。后台存在公共权重和依赖下载。

结论适用于本轮单请求与固定长度。BM64 带来可重复的首 Token 和完整请求收益，Decode 没有明确改善。实验使用独立扩展，生产路由沿用现有配置。下一步在候选路由覆盖的其他行数上验证正确性与收益边界，再决定是否接入。该实验未测量 vLLM 或 SGLang。

复现基于 baddd4a 的 csrc/optimized/int4_gemm_ordered_bn32.cu。复制为 candidate.cu，应用 candidate.patch，以 torch.utils.cpp_extension.load 构建 prefill25_bm64，SM120、-O3、-lineinfo、--ptxas-options=-v。构建日志记录每线程 56 个寄存器、每 block 24704 字节静态共享内存和零 spill。使用 Prefill-21 的 src、已编译依赖和该扩展运行 trial.py，再运行 analyze.py。原始记录位于 result.json，各对比值位于 comparison.json。
