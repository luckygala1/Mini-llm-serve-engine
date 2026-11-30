# Mini LLM Serve Engine

<p align="center">
  <strong>面向 Qwen3.5-27B 混合 Attention/GDN 模型的单卡 INT4 推理优化实验</strong>
  <br/>
  <em>从 CUDA Kernel 到完整 Decode 执行路径：以 Profiling 驱动优化，以 vLLM / SGLang 作为外部性能参照。</em>
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%205090%20%7C%20SM120-76B900"/>
  <img alt="Quantization" src="https://img.shields.io/badge/Weights-INT4%20Group128-blue"/>
  <img alt="Decode" src="https://img.shields.io/badge/Decode-CUDA%20Graph-orange"/>
  <img alt="Speculative decoding" src="https://img.shields.io/badge/Speculative%20Decoding-Not%20included-lightgrey"/>
</p>

## 项目概览

这是一个围绕 Qwen3.5-27B 混合 Attention/Gated DeltaNet（GDN）架构构建的单 GPU 推理引擎与性能优化项目。项目重点不是复刻某个通用 serving 框架，而是参考 [Token Rush](https://github.com/zyhector/token-rush) 的 **profiling → 定位瓶颈 → 针对性优化 → 完整模型验证** 方法，逐步优化普通（non-speculative）Prefill 和 Decode 路径。

当前优化覆盖：

- **INT4 权重路径：** GPTQ / AWQ Group-128 权重布局、CUDA C++ GEMV、Vec4 加载、按形状路由，以及 Prefill GEMM 实验。
- **Decode 执行路径：** 单请求 Greedy CUDA Graph、Graph Replay、paged KV、GDN recurrent state 管理。
- **Kernel Fusion：** MLP Gate/Up、Norm、GDN convolution、Attention preparation、Paged Attention output gate。
- **性能分析：** Nsight Systems 时间线与 Graph 节点归因、算子微基准、AB/BA 配对、逐步 logits 和跨引擎对照。

**范围说明：** 当前冻结版的外部性能比较是单请求、Greedy、固定输出长度的稳态 Decode 测试；它不是多用户高并发 serving 吞吐测试。项目不包含 MTP、DFlash 或其他 speculative decoding。完整请求的 TTFT / E2E 仍有明显优化空间，见下方结果。

## 性能结果

### RTX 5090 单请求稳态 Decode

同一张 RTX 5090、同一份公共 Shared-W4 27B AWQ checkpoint、相同 Prompt Token IDs、BF16 KV、Greedy、每次生成 256 个 Token。TPOT 使用第 33 至第 240 个 CPU 可见输出之间的时间间隔，排除 Prefill、预热和首次 Graph Capture。

| 输入长度 | Mini Engine | vLLM 0.34.0 | SGLang 0.5.23 |
|---:|---:|---:|---:|
| 128 tokens | **90.91 tok/s** | 77.54 tok/s | 89.72 tok/s |
| 2048 tokens | **90.85 tok/s** | 77.21 tok/s | 89.17 tok/s |

相同数据换算为 TPOT：

| 输入长度 | Mini Engine | vLLM | SGLang |
|---:|---:|---:|---:|
| 128 tokens | **11.00 ms/token** | 12.90 ms/token | 11.15 ms/token |
| 2048 tokens | **11.01 ms/token** | 12.95 ms/token | 11.21 ms/token |

在这两档单请求稳态 Decode 测试中，Mini Engine 的 TPOT 比 vLLM 低约 **14.7% / 15.0%**，比 SGLang 低约 **1.3% / 1.9%**。短档三引擎生成的 256 个 Token IDs 一致；长档 SGLang 与 Mini 的生成序列出现分叉，因此长档吞吐比较应理解为相同输入与配置下的运行时间比较，而不是完全相同续文的逐 Token 对照。

### 必须同时披露：TTFT 与完整请求 E2E

同一冻结版的三引擎结果如下。E2E 是从请求执行到最后一个输出 Token 可见的完整请求时间，包含 Prefill 与 Decode；不包含模型加载、Tokenizer 和 HTTP 服务时间。

| 输入长度 | 引擎 | TTFT | E2E（256 输出） |
|---:|---|---:|---:|
| 128 | Mini Engine | 766.72 ms | 3571.52 ms |
| 128 | vLLM | 108.35 ms | 3389.92 ms |
| 128 | SGLang | 57.12 ms | 2898.90 ms |
| 2048 | Mini Engine | 11943.54 ms | 14770.64 ms |
| 2048 | vLLM | 482.13 ms | 3784.11 ms |
| 2048 | SGLang | 498.25 ms | 3357.12 ms |

**结论：当前领先的是稳态 Decode，不是 TTFT 或 E2E。** Mini Engine 的 Prefill 和请求首 Token 路径仍明显落后于 vLLM / SGLang。Tensor Core Prefill 是一个显式可选实验路由，有显著 TTFT 收益，但因少量全词表 logits 离群差异，尚未作为默认冻结路径。不要把单项 Prefill 实验收益与上表冻结版 E2E 混为一谈。

> **Benchmark 口径与全部原始数据：** [冻结验收报告](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) · [逐次三引擎数据](results/shared_w4/20261130_token_rush_ordinary_inference/comparison.json)

## 模型架构与主要瓶颈

模型实现位于 `src/mini_llm/models/qwen3_5/`。它采用混合 Attention/GDN Decoder：16 层 Full Attention 与 48 层 Gated DeltaNet。两类层有不同的历史状态：

- Full Attention 使用分页 KV Cache，Decode 时读取历史 K/V。
- GDN 使用固定形状的 recurrent state 和 convolution state，逐 Token 更新。

MLP 是主要权重计算路径之一：每层包含 Gate、Up、Down 三个投影；此外还有 Attention/GDN 投影和大词表 LM Head。单 Token Decode 的线性层接近 GEMV，权重读取、INT4 解包和归约组织很关键；Prefill 有多行 Token 共享权重，更适合 GEMM。因此项目分别优化 Decode GEMV 和 Prefill GEMM，而不是用同一个 Kernel 覆盖所有场景。

```mermaid
flowchart TD
    A[Prompt Tokens] --> B[Prefill]
    B --> C[Hybrid Decoder]
    C --> D[48 GDN Layers]
    C --> E[16 Full Attention Layers]
    D --> F[Recurrent + Conv State]
    E --> G[Paged KV Cache]
    F --> H[LM Head]
    G --> H
    H --> I[Greedy Token]
    I --> J[CUDA Graph Replay]
    J --> C
```

## 优化路线

优化顺序由实际 Profile 决定，而不是按算子目录罗列。

| 阶段 | 观察到的问题 | 优化方法 | 验证方式 |
|---|---|---|---|
| 1. Decode GEMV | Nsight Systems 显示自研 INT4 GEMV 是主要 Decode 热点 | Group-128 数学重构、Thread Fold4、W4 CTA 调优、Vec4 向量化加载、shape-specific dispatch | 真实矩阵微基准、完整模型 TPOT、数值检查 |
| 2. Decode Fusion | GEMV 变快后，小算子与中间张量边界变得更明显 | Gate/Up 合并、SiLU×Up epilogue、RMSNorm/Gated RMSNorm、GDN Conv + state update + SiLU | Kernel A/B、Graph 节点统计、完整模型配对 |
| 3. Prefill GEMM | Prefill Profile 显示量化 GEMM 占据主要 Kernel 时间 | Ordered SIMT GEMM、BM16/BM32/BM64、按投影与输入行数分派、LM Head tail 计算 | 不同 Prompt 长度 TTFT、完整请求、logits 对照 |
| 4. Attention / KV | Q/K 准备、分页 KV 写入、Paged K8 输出后处理仍有独立边界 | 有序 Q/K 统计与 RoPE 融合、直接写物理 KV slot、Paged K8 merge + output gate | 跨页 Graph Replay、逐位 logits、Nsight 节点和 TPOT |
| 5. GDN State | 每步存在 recurrent state D2D copy | 复用已安装 FLA recurrent kernel，输入/输出 state 原地别名写回 | 单层状态逐位检查、完整模型 logits、Memcpy 时间线 |

### INT4 GEMV：从归约到访存

Group-128 中同组权重共享 scale / minimum：

```text
w_i = q_i * scale_g + min_g
sum(w_i * x_i)
  = scale_g * sum(q_i * x_i) + min_g * sum(x_i)
```

首版 group128 在每个量化组内做两次 Warp Reduction，长 K 的 Down 形状出现退化。Thread Fold4 改为每个 Lane 在寄存器中完成本组四元素的局部计算，立即应用该组 scale/min 并累加到线程私有 FP32 accumulator，所有 Group 处理完后再做 Warp Reduction。之后继续调优 W4/W8/W16，并对适合的形状使用 Vec4 连续加载。

关键点：**首版每组两次归约是历史实现的问题，不是当前 Thread Fold4/W4/Vec4 的计算方式。** 详细历史版本、源码和原始配对数据见 [普通推理优化对照](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md) 及仓库历史提交。

### Kernel Fusion：减少边界而不改变数值合同

- MLP：合并共享输入的 Gate/Up 投影，并融合 `SiLU(Gate) × Up`。
- Norm：针对单 Token 固定形状融合归约、归一化和权重缩放；保留原 BF16 舍入点。
- GDN：融合 Conv state update 与 SiLU；进一步复用 FLA recurrent kernel 原地写回 FP32 state。
- Attention：融合有序 Q/K 统计、Norm、partial RoPE 和布局准备；直接写入分页 KV；Paged K8 merge 融合输出 gate。

Split-K + ResidualNorm 做过真实形状的独立实验，但六种配置共 36 对全部慢于原路径，因此没有进入冻结配置。负结果和原因也保留在实验记录中。

## 架构与代码入口

| 子系统 | 主要实现 |
|---|---|
| Hybrid Qwen 模型 | `src/mini_llm/models/qwen3_5/model.py` |
| Scheduler / Request 生命周期 | `src/mini_llm/engine/scheduler.py`、`sequence.py`、`llm_engine.py` |
| Paged KV 与 Block 管理 | `src/mini_llm/engine/block_manager.py`、`kv_cache_manager.py` |
| CUDA Graph Decode | `src/mini_llm/engine/cuda_graph_runner.py`、`hybrid_model_runner.py` |
| INT4 GEMV / GEMM 路由 | `src/mini_llm/ops/int4_linear.py`、`csrc/optimized/` |
| Attention 准备与融合 | `src/mini_llm/ops/attention_decode_prepare.py`、`src/mini_llm/attention/` |
| GDN 融合 | `src/mini_llm/ops/gdn_conv_pack.py`、`gdn_ab_gates.py` |
| Residual + Norm | `src/mini_llm/ops/residual_norm.py` |

## 运行与复现

模型权重不随仓库分发。当前冻结版的 GPU 验收依赖 RTX 5090 / SM120、已编译 Shared-W4 CUDA 扩展、固定模型目录和固定 Prompt artifact。不同实验的 checkpoint 不可混用：内部量化/Kernel 实验与外部三引擎对照采用的权重配置可能不同。

建议先检查 CLI 和环境：

```bash
python run_hybrid.py --help
python -m pytest -q
```

冻结版 RTX 5090 复现命令、参数、模型与 Prompt 约束、环境版本、源码/扩展 SHA256 见：

- [TOKEN_RUSH_ORDINARY_INFERENCE.md](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md)
- [冻结版结果与完整验收](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md)
- [原始 Mini / vLLM / SGLang 时间戳](results/shared_w4/20261130_token_rush_ordinary_inference/)

这些命令需要项目对应的 CUDA 扩展和模型文件已准备好；仓库不包含模型权重，也不承诺在任意 GPU 上直接复现 RTX 5090 的数字。

## 正确性与性能验收

每个进入冻结配置的优化都经过适用的分层检查：

1. 算子级输出与参考路径对照。
2. 固定输入、多次 Graph Replay 和状态更新检查。
3. 完整 BF16 logits 有限性与逐位比较（适用于要求严格等价的 Decode 路径）。
4. AB/BA 交替配对，报告中位 TPOT / TTFT / E2E。
5. 独立 Nsight Systems 捕获，用于归因，不把 Profiler 下的时间当作正式性能数字。
6. 保存环境、源码、权重、扩展哈希及原始 JSON/日志。

Tensor Core Prefill 保持显式可选，因为虽然 TTFT 有明显改善，Teacher-Forced 测试仍观察到少量 argmax 变化和局部 logits 偏差；质量敏感的冻结配置继续使用有序 GEMM。

## 与 Token Rush 的关系

本项目**参考 Token Rush 的普通推理优化方法和 Step 1–11 的技术路线**，但模型执行组织、分页 KV、GDN 状态管理和调度设计按本项目实现。Token Rush 是方法参照，不是最终性能基线；最终外部对照使用同一硬件、同一权重和固定请求配置下的 vLLM / SGLang。

本项目不包含 speculative decoding。当前目标是把普通 Prefill / Decode 路径的瓶颈定位、Kernel 优化、完整模型验证和性能取舍讲清楚。

## 文档

- [普通推理优化路线与 Token Rush 对照](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md)
- [简历与面试项目要点](docs/experiments/TOKEN_RUSH_PROJECT_BRIEF.md)
- [冻结版 RTX 5090 三引擎结果](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md)

## Third-party notices

集成代码的第三方许可与归属说明见 [THIRD_PARTY_NOTICES.integration.md](THIRD_PARTY_NOTICES.integration.md) 和 [licenses/](licenses/)。
