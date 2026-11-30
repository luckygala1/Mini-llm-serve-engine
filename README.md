# Mini LLM Serve Engine

<p align="center">
  <strong>Qwen3.5-27B INT4 推理优化</strong><br/>
  <em>面向 RTX 5090 的单卡混合 Attention / Gated DeltaNet 推理引擎</em>
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%205090%20%7C%20SM120-76B900"/>
  <img alt="Weights" src="https://img.shields.io/badge/Quantization-INT4%20Group128-blue"/>
  <img alt="Decode" src="https://img.shields.io/badge/Decode-CUDA%20Graph-orange"/>
</p>

## 性能表现

在 RTX 5090 上，使用相同的公共 27B Shared-W4 AWQ 权重、BF16 KV、单请求 Greedy Decode 和 256 个输出 Token，对比 Mini Engine、vLLM 0.34.0 与 SGLang 0.5.23。

| 输入长度 | Mini Engine | vLLM | SGLang |
|---:|---:|---:|---:|
| 128 tokens | **90.91 tok/s** | 77.54 tok/s | 89.72 tok/s |
| 2048 tokens | **90.85 tok/s** | 77.21 tok/s | 89.17 tok/s |

在这两档稳态 Decode 测试中，Mini Engine 相比 vLLM 快约 **14.7% / 15.0%**，相比 SGLang 快约 **1.3% / 1.9%**。

> 以上是单请求稳态 Decode 性能，不代表高并发吞吐。当前 TTFT 和完整请求 E2E 仍落后于 vLLM / SGLang；Tensor Core Prefill 保留为可选实验路径，尚未纳入上述冻结配置。

完整测试条件、逐次数据和性能报告见 [RTX 5090 三引擎对照](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md)。

## 优化历程

项目参考 [Token Rush](https://github.com/zyhector/token-rush) 的普通推理优化思路，以 Profiling 定位瓶颈，再针对模型执行路径逐步优化：

- **INT4 GEMV：** 基于 Group-128 量化重构计算，优化 Warp Reduction、Thread Fold4、W4 线程布局与 Vec4 向量化加载。
- **CUDA Graph：** 将单 Token Decode 纳入 Graph Replay，减少逐层 Kernel Launch 与主机参与。
- **Kernel Fusion：** 优化 MLP Gate/Up、SiLU Epilogue、RMSNorm、GDN 卷积及状态更新。
- **Attention / KV：** 融合 Q/K 准备、分页 KV 写入与 Paged Attention 输出 Gate，减少中间张量和独立 Kernel。
- **Prefill：** 优化 INT4 GEMM Tile 与投影路由，并验证可选 Tensor Core 路径。

项目不包含 MTP、DFlash 或其他投机解码；重点是普通 Prefill / Decode 路径的 CUDA Kernel 与执行流程优化。

## 技术栈

CUDA C++ · Triton · PyTorch · CUDA Graph · Nsight Systems · GPTQ / AWQ INT4 · Paged KV Cache

## 文档

- [面试准备 01：模型架构与性能瓶颈推导](docs/interview/01_MODEL_ARCHITECTURE.md)
- [普通推理优化路线与 Token Rush 对照](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md)
- [简历与面试项目要点](docs/experiments/TOKEN_RUSH_PROJECT_BRIEF.md)
- [完整性能数据与验收记录](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md)
