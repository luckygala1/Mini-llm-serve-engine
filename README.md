# Mini LLM Serve Engine

<p align="center">
  <strong>面向 27B 混合 Attention / Gated DeltaNet 架构的自研单卡推理引擎与全栈性能优化</strong>
  <br/>
  <em>从 Serving 底座（Paged KV / Prefix Cache / Continuous Batching）到 CUDA C++、Inline PTX、Triton 融合算子与全链路 CUDA Graph</em>
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%205090%20%7C%20SM120-76B900?style=flat-square"/>
  <img alt="Decode" src="https://img.shields.io/badge/27B%20Decode-90.91%20tok%2Fs%20(11.00%20ms)-blue?style=flat-square"/>
  <img alt="vs vLLM" src="https://img.shields.io/badge/TPOT%20vs%20vLLM---15.02%25-brightgreen?style=flat-square"/>
  <img alt="vs SGLang" src="https://img.shields.io/badge/TPOT%20vs%20SGLang---1.85%25-brightgreen?style=flat-square"/>
  <img alt="Parity" src="https://img.shields.io/badge/Logits%20Parity-510%20Steps%20Bitwise%20Exact-orange?style=flat-square"/>
</p>

---

## 核心成果速览

本项目围绕 **27B 混合架构大模型（Qwen3.5 `qwen3_5_text`：64 层 = 16 层 GQA Full Attention + 48 层 Gated DeltaNet，248K 词表）**，在自研轻量级推理引擎上完成从端到端 Serving 底座到单卡 **RTX 5090 (SM120)** 极致 Decode 性能的全栈推理优化（**每步完整执行 27B 参数，无投机解码**）：

- **同卡同权重稳态 Decode 超越主流框架**：统一加载公共 **Shared-W4 AWQ g128** 权重、BF16 KV、单请求 Greedy 生成 256 token 时，128 / 2048 输入稳态 Decode 分别达到 **90.91 / 90.85 tok/s（11.00 / 11.01 ms/token）**，稳态 TPOT 较 **vLLM 0.34.0 降低 14.71% / 15.02%**，较 **SGLang 0.5.23 降低 1.31% / 1.85%**。
- **全链路系统级带宽与调度压榨**：从同权重初始基线（`61.34 / 51.31 tok/s`）累计提升 **+48.2% / +77.1%**（TPOT 降幅 **32.5% / 43.5%**）；基于 Nsight Systems 节点归因将单步 CUDA Graph 内核节点数从 **2,681 压降至 793（短档）/ 825（长档）**，减少 **70%+** 调度节点，并消除每步 **48 × 3 MiB = 144 MiB** 的 GDN 递归状态设备内拷贝。
- **手写底层算子全栈覆盖**：自研 **SM120 Inline PTX `mma.sync.aligned.m16n8k8` Tensor Core 分页解码（Paged K8）**、**无损指数打包 BF16 LM Head（权重访存减 21.95%）**、**CUDA C++ INT4 Group-128 GEMV 簇** 及 **多类 Triton 精确融合算子**。
- **零幻觉的工程验收纪律**：最终 Decode 组合在 128 / 2048 两档共 **510 步全词表 BF16 logits 与基线逐位一致（`max_abs_diff = 0`）**，34 项 CUDA 回归测试全部通过；所有正负实验（含 Split-K 负优化归因、可选 Tensor Core Prefill 路由）均保留原始日志、哈希与复算脚本。

> **评测边界说明**：首页三引擎对比为**单请求、Greedy、BF16 KV、关闭前缀缓存、无投机解码**的稳态 Decode 基准。当前领先项为稳态 Decode TPOT；冻结基线中 Prefill 仍采用严格有序 GEMM，因此完整请求 TTFT / E2E 高于 vLLM / SGLang（下表完整披露；实验性 Tensor Core Prefill 可将 49–2048 token 的 TTFT 降低 **57.5%–64.4%**，见后文）。

---

## 性能基准（RTX 5090 · SM120）

### 1. 同卡同权重三引擎对照

**实验环境与口径**：NVIDIA GeForce RTX 5090（SM120，Driver `610.57.04`）、PyTorch `2.13.0+cu132`、vLLM `0.34.0`、SGLang `0.5.23`。三引擎加载同一份经 SHA256 校验的公共 Shared-W4 AWQ g128 权重、相同输入 Token IDs，单请求 Greedy 生成 256 token，关闭 Prefix Cache。每档顺序运行 3 次取中位数；稳态 Decode 统一取 CPU 可见第 `#33–#240` 输出间的 207 个间隔（排除 Prefill、预热与首次 Capture）。

| 输入长度 | 引擎 | 稳态 Decode ↑（tok/s） | 稳态 TPOT ↓（ms） | 相对 TPOT 变化 | TTFT ↓（ms） | 完整请求 E2E ↓（s） | 256-token 续文一致性 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 128 | **Mini Engine** | **90.91** | **11.00** | 基准 | 766.72 | 3.57 | 三引擎全一致（256/256） |
| 128 | vLLM 0.34.0 | 77.54 | 12.90 | **Mini 低 14.71%** | 108.35 | 3.39 | 一致（256/256） |
| 128 | SGLang 0.5.23 | 89.72 | 11.15 | **Mini 低 1.31%** | **57.12** | **2.90** | 一致（256/256） |
| 2048 | **Mini Engine** | **90.85** | **11.01** | 基准 | 11,943.54 | 14.77 | 与 vLLM 全一致（256/256） |
| 2048 | vLLM 0.34.0 | 77.21 | 12.95 | **Mini 低 15.02%** | **482.13** | 3.78 | 一致（256/256） |
| 2048 | SGLang 0.5.23 | 89.17 | 11.21 | **Mini 低 1.85%** | 498.25 | **3.36** | 第 47 / 21 / 21 步分叉\* |

*\*注：SGLang 为兼容 48 层 GDN 的 96 列投影使用了进程内 Marlin `N=96→128` 零填充适配（[sglang_pad.py](results/shared_w4/20261129_decode_same_batch/sglang_pad.py)），2048 档三次运行分别在第 47、21、21 个输出与 Mini / vLLM 产生分叉。原始时间戳与校验报告见 [冻结验收报告](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) 与 [comparison.json](results/shared_w4/20261130_token_rush_ordinary_inference/comparison.json)。*

### 2. Decode 吞吐演进：从 51.31 到 90.85 tok/s

![同权重下六个里程碑版本的稳态 Decode 速率：128-token 输入由 61.34 提升至 90.91 tok/s，2048-token 输入由 51.31 提升至 90.85 tok/s。](assets/readme/decode-progress.png)

> 除 Shared-W4 AWQ 阶段（496 个量化矩阵）外，前期自量化 **GPTQ+MSE g128**（401 个量化矩阵）阶段亦通过 W4 / Vec4 INT4 GEMV 与 Norm 融合，将 RTX 5090 单请求稳态 TPOT 从 **27.80 ms 降至 15.76 ms（1.76×，-43.20%，8/8 轮更快）**，详见 [GPTQ 累计验收报告](results/vec4_stack/20261125_878854c/SUMMARY.md)。

---

## 系统架构与瓶颈建模

### 目标模型特征与单卡约束

27B 混合架构（`src/mini_llm/models/qwen3_5/`）采用 **64 层异构 Decoder**：

| 维度 | 配置 | 推理优化含义 |
| --- | --- | --- |
| 主干与 MLP | `hidden=5120`, `intermediate=17408`, SwiGLU | 单 token Decode 为典型 **Memory-Bound GEMV**，64 层 Gate/Up + Down 构成最大权重访存大头 |
| 16 层 Full Attention | `24 Q / 4 KV`（6:1 GQA），`head_dim=256`，`partial_rotary=64` | 需维护随序列增长的 **BF16 Paged KV Cache**（每 token 64 KiB），长上下文读取与 Q/K 准备易成瓶颈 |
| 48 层 Gated DeltaNet | Causal Conv1d + Gated Delta Rule Recurrent（FLA） | 状态大小固定（每层 **3 MiB FP32** 递归状态），但存在频繁状态拷贝与大量小算子边界 |
| 词表输出头 | `vocab_size=248,320` 稠密 BF16 LM Head（2.54 GB） | 单次执行需读取 2.54 GB 权重，在未优化前单算子即占 **1.63 ms/token** |

### 引擎分层架构

```mermaid
flowchart TB
    subgraph L1["Serving 引擎层（Mini-vLLM 底座）"]
        A["LLMEngine & Sampler"] --> B["Scheduler（Token Budget / Chunked Prefill / Continuous Batching）"]
        B --> C["BlockManager & KVCacheManager（分页 KV + 链式 Block Hash Prefix Cache）"]
        B --> D["GDNStateManager（请求独占 Conv / FP32 Recurrent 状态槽）"]
    end

    subgraph L2["执行调度层（HybridModelRunner）"]
        E["Eager Prefill 路径<br/>Ordered BN32/BM32/BM64 GEMM / 可选 Tensor Core 解包路由"]
        F["DecodeGraphSession（全链路 CUDA Graph + 跨请求复用）<br/>64 层前向 → Packed LM Head → Argmax → GPU 侧 Token/Position/Slot 推进"]
    end

    subgraph L3["底层自研算子层（CUDA C++ / Inline PTX / Triton）"]
        G["CUDA C++ INT4 g128 GEMV<br/>代数分解 · Vec4 · 形状感知重排 · 固定成对 Down"]
        H["CUDA C++ 无损打包 BF16 LM Head<br/>8-bit 尾数 + 4-bit 指数流 + 逃逸表"]
        I["Inline PTX Paged K8 Attention<br/>mma.sync.aligned.m16n8k8 + 融合 Sigmoid Gate"]
        J["Triton 融合算子 & 零拷贝状态<br/>精确 Q/K Norm+RoPE+KV 直写 · Residual+Norm · GDN ConvPack · FLA 原地更新"]
    end

    L1 --> E
    L1 --> F
    E --> G
    F --> G
    F --> H
    F --> I
    F --> J
```

---

## Profiling 驱动的深度优化拆解

参考 [Token Rush](https://github.com/zyhector/token-rush) 的工程范式：**Nsight Systems 采集真实 Graph Replay 时间线 → 按硬件热点排序 → 单算子隔离微基准 + 逐位数值校验 → 整机 AB/BA 交替配对验收 → 刷新时间线进入下一轮**。

![推理优化瓶颈转移路线：从 Graph 捕获与 INT4 GEMV、LM Head 压缩、长上下文 Paged K8、算子融合到 GDN 原地写回与 Prefill 实验。](assets/readme/inference-bottlenecks.png)

### 1. 内存带宽压榨 ①：CUDA C++ INT4 Group-128 GEMV 与形状感知重排

- **核心问题**：2048-token 基线时间线中，432 次 INT4 GEMV 合计占 **11.34 ms/步**，其中 128 次 MLP Gate/Up 与 Down 投影即占 **7.54 ms/步**。
- **底层实现（[int4_gemv_group128.cu](csrc/optimized/int4_gemv_group128.cu)）**：
  - **组内代数分解 + 最终 Warp Shuffle**：将 `∑(q·scale + min)·x` 改写为 `scale·∑(q·x) + min·∑x`，每个 lane 在寄存器内折叠 4 个元素后再跨组累加，全部 group 结束后仅做一次 `__shfl_down_sync` 归约。
  - **按投影形状定制布局与调度**：合并 MLP Gate/Up（`34816×5120`）并采用相邻行双行 CTA 读取；对 64 个 MLP Down（`5120×17408`）定制**固定 17 轮成对 32-bit 读取循环**，消除内层奇偶分支，寄存器占用从 **39 降至 34（0 spill）**；GDN 的 `A/B` 合并投影走辅助 CUDA Stream 与主流并行。
- **实测收益**：固定成对 Down 单算子微基准降 **5.25%**（`32.25 → 30.56 µs`，12/12 胜，FP32 逐位一致），驱动整机 128 / 2048 档 TPOT 分别下降 **1.10% / 1.23%**（4/4 胜）。

### 2. 内存带宽压榨 ②：无损指数打包 BF16 LM Head CUDA Kernel

- **核心洞察**：`248,320 × 5,120` 稠密 BF16 LM Head（2.54 GB）单次前向即耗时 **1.629 ms**。统计真实权重分布发现，**99.9764%** 的 BF16 权重指数落在 `[109, 123]` 仅 15 个离散值内。
- **底层实现（[bf16_lm_head_packed.cu](csrc/optimized/bf16_lm_head_packed.cu)）**：
  - 将每个 BF16 权重的 `sign + 7-bit mantissa` 打包为 8-bit 连续流，常见指数压缩为 4-bit 编码流，编码 `15` 作为逃逸标志查 128 元素分组的侧表，**100% 无损逐位还原原始 BF16 权重**。
  - 4-warp 向量化 `uint2` 激活加载 + 在线位拼装解包 + FP32 FMA 累加，40 寄存器、0 spill。
- **实测收益**：权重体积与访存量直接减少 **21.95%**（`2.54 GB → 1.98 GB`）；单算子延迟从 PyTorch `1.629 ms` 降至 **`1.197 ms`（-26.53%）**，较同几何未压缩 BF16（`1.498 ms`）降 **20.08%**（10/10 胜）；整机 128 / 2048 档 TPOT 分别下降 **2.62% / 2.56%**。

### 3. 长上下文 Attention：内联 PTX Tensor Core 分页解码（Paged K8）+ 融合门控

- **核心问题**：2048-token 下 16 层变长 SDPA + KV Gather 累计耗时达 **2.66 ms/步**，导致长档比短档慢 **3.18 ms/token**。
- **底层实现（[paged_attention_k8.cu](csrc/optimized/paged_attention_k8.cu) · [paged_k8.py](src/mini_llm/attention/paged_k8.py)）**：
  - 针对 GQA `4 KV × 6 Q`、`head_dim=256`、`16-token/page` 结构，手写 SM120 内联 PTX 指令 `mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32`，通过 `Block Table` 直接索引非连续物理 KV 页（零 gather、零拷贝），按 128-token tile 分块并行计算 `QK` 与 `PV`。
  - **精确数值对齐**：逐层定位发现早期 K8 在长序列第 `#131` 步出现 1-ULP 差异源于尾块缩放舍入顺序；在 Triton `merge_tiles` 中精确复现 PyTorch/CUTLASS 的尾块 FMA 公式 `fma(inv_denom, new, (inv_denom * scale) * carry)`，实现 **764 步固定续文全词表 logits 逐位一致**。
  - **输出门控融合**：将后置 BF16 Sigmoid + 乘法直接融进 `merge_tiles` 写回（40 寄存器、0 spill），额外消除 **32 个 GPU 节点**。
- **实测收益**：单层长上下文 Attention 延迟从 `131.23 → 22.55 µs`（**-82.81%**），16 层累计从 `2.12 → 0.57 ms`；2048 档整机 TPOT 从 **`14.21 → 12.52 ms`（-11.89%，4/4 胜）**，门控融合另降 **0.51%**。

### 4. 全链路 CUDA Graph、Triton 极致融合与 GDN 零拷贝（Graph 节点 `2,681 → 793`）

- **全链路 CUDA Graph + 跨请求复用（[cuda_graph_runner.py](src/mini_llm/engine/cuda_graph_runner.py)）**：
  - 将 64 层前向、LM Head、Greedy Argmax、GPU 侧 Token Feedback 与 Position/KV Slot 更新整体捕获；实现单槽位跨请求复用，消除每请求冷捕获开销，首次 Decode 延迟由 **150.61 ms 降至 16.50 ms（-88.99%）**。
- **GDN Recurrent State 零拷贝原地更新（[gdn_inplace_state.py](src/mini_llm/ops/gdn_inplace_state.py)）**：
  - 审计已安装的 FLA v0.6.0 recurrent kernel，确认每个 CTA 独占单个 head 内互不重叠的 V 列区间（先完整加载再写回同区间），将输入与输出 state 指针安全别名至同一预分配 FP32 Tensor。
  - 每步消除 **48 次、单次 3 MiB、合计 144 MiB** 的 D2D 拷贝，单层延迟降 **37.61%**，整机 128 / 2048 档 TPOT 再降 **1.69% / 1.35%**（6/6 胜）。
- **Profiling 驱动的 Triton 算子融合链**：

| 融合阶段 | Nsight 定位热点 | 底层实现关键点 | 短档节点变化 / 步 | 微基准收益 | 整机 TPOT 收益（128 / 2048） | 证据报告 |
| --- | --- | --- | --- | ---: | ---: | --- |
| **GDN Conv + 布局融合** | 48 次 QKV/Z 转换 + 96 次 Q/K 头展开拷贝 | 在 4 阶 Causal Conv 内直接写出 recurrence 目标布局 | `-144`（1753→1609） | **-70.09%**（213→63.8 µs） | **-1.41% / -1.45%**（6/6） | [报告](results/shared_w4/20261129_decode_gdn_conv_pack/SUMMARY.md) |
| **Attention QKV 准备融合** | 16 层 QKV 准备与门控占 528+48 节点 | 融合 Norm 运算、Partial RoPE 与连续 Q/K/V/gate 写出，消除重排拷贝 | `-352`（1609→1257） | **-64.26%**（591→211 µs） | **-4.28% / -4.21%**（6/6） | [报告](results/shared_w4/20261129_decode_attention_prepare/SUMMARY.md) |
| **Residual + RMSNorm 融合** | 128 组投影转换 + 残差加 + RMSNorm | 单 kernel 保留两次 BF16 舍入点，双路输出残差与归一化输入 | `-256`（1257→1001） | **-45.78%**（348→189 µs） | **-1.58% / -1.56%**（6/6） | [报告](results/shared_w4/20261129_decode_residual_norm/SUMMARY.md) |
| **精确 Q/K 归约融合** | 剩余 16 层 Q/K 统计准备占 192 节点 | 在 Triton 内显式复现 PyTorch Q(32-lane)/K(64-lane) 降序归约树（SM120 编译 **0 Shared Mem / 0 Barrier**） | `-176`（1001→825） | **-90.23%**（212→20.7 µs） | **-2.34% / -2.27%**（6/6） | [报告](results/shared_w4/20261129_decode_attention_exact_norm/SUMMARY.md) |
| **分页 KV 物理槽直写** | 16 层 × 2 次独立 `index_copy_` | 准备 kernel 读取 GPU `slot_mapping` 直写物理分页缓存，消除中间 K/V 张量 | `-32`（825→793） | **-70.50%**（69.7→20.6 µs） | **-0.65% / -0.68%**（6/6） | [报告](results/shared_w4/20261130_attention_direct_paged_kv/SUMMARY.md) |
| **最终三项联合验收** | KV 直写 + K8 门控 + GDN 原地写回 | 同进程 6 组 AB/BA 交替开关 + 510 步全词表 BF16 logits 逐位校验 | 短档 **793** / 长档 **825**，D2D 拷贝 **0** | — | **-2.31% / -2.66%**（12/12 胜，0 误差） | [报告](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) |

### 5. 负面实验与架构取舍（为什么有些优化没有合入默认路径）

- **否决 Split-K INT4 GEMV（[Split-K 负结果报告](results/shared_w4/20261130_split_k_residual/SUMMARY.md)）**：
  - 在 MLP Down（`5120×17408`）、Attention O（`5120×6144`）、GDN Out（`5120×6144`）三种投影、6 种切分配置共 **36 组配对测试中全部变慢（退化 +3.36% ~ +42.69%，0/36 胜）**。
  - **硬件归因**：原 GEMV 每次已发出 **5,120 个 CTA** 足以饱和 RTX 5090 SM，继续沿 K 维切分虽然将网格扩大到 10,240–25,600，却引入每投影 **40–160 KiB** 的 FP32 partial 额外写读流量，并将融合 Residual Norm epilogue 延迟从 `1.56 µs` 推高至 `2.06–3.08 µs`。
- **可选 Tensor Core Prefill 实验路由（[Prefill 实测报告](results/shared_w4/20261130_tensor_core_prefill_route/SUMMARY.md)）**：
  - 在不增加常驻权重的前提下，通过 `--tensor-core-prefill mlp-gdn-upper-half` 对 49–128 行输入执行物理布局直读在线 INT4 解包 + BF16 Tensor Core GEMM，将 49–2048 token 的 **TTFT 降低 57.45%–64.44%**（128 档 `742.31 → 265.92 ms`，2048 档 `11,948.77 → 4,311.95 ms`，42 对贪心生成输出全部一致）。
  - 因 Math Teacher Forcing 局部出现全词表 logits 偏差（虽 Top-1 仍匹配且 KL 仅 `0.000127`），为保证冻结主线严格逐位精度口径，该能力保留为显式可选路由。

---

## 核心源码与文档导航

| 模块类别 | 关键文件 | 核心职责 |
| --- | --- | --- |
| **CUDA C++ / PTX 算子** | [int4_gemv_group128.cu](csrc/optimized/int4_gemv_group128.cu) · [bf16_lm_head_packed.cu](csrc/optimized/bf16_lm_head_packed.cu) · [paged_attention_k8.cu](csrc/optimized/paged_attention_k8.cu) · [int4_gemm_ordered_bn32.cu](csrc/optimized/int4_gemm_ordered_bn32.cu) | INT4 g128 GEMV 簇、无损指数打包 BF16 LM Head、SM120 Inline PTX Paged K8、有序 BN32/BM32/BM64 Prefill GEMM |
| **Triton 融合算子** | [attention_decode_prepare.py](src/mini_llm/ops/attention_decode_prepare.py) · [residual_norm.py](src/mini_llm/ops/residual_norm.py) · [gdn_conv_pack.py](src/mini_llm/ops/gdn_conv_pack.py) · [gdn_inplace_state.py](src/mini_llm/ops/gdn_inplace_state.py) · [int4_prefill.py](src/mini_llm/ops/int4_prefill.py) | 精确归约 Q/K 准备+RoPE+KV 直写、Residual+RMSNorm、GDN ConvPack、FLA 原地状态写回、Tensor Core 在线解包 |
| **Attention 后端** | [paged_k8.py](src/mini_llm/attention/paged_k8.py) · [graph_paged.py](src/mini_llm/attention/graph_paged.py) · [fused_gather.py](src/mini_llm/attention/fused_gather.py) | Paged K8 归约与融合 Sigmoid Gate、CUDA Graph 兼容分页注意力后端 |
| **Serving 引擎与图执行** | [llm_engine.py](src/mini_llm/engine/llm_engine.py) · [scheduler.py](src/mini_llm/engine/scheduler.py) · [block_manager.py](src/mini_llm/engine/block_manager.py) · [gdn_state_manager.py](src/mini_llm/engine/gdn_state_manager.py) · [cuda_graph_runner.py](src/mini_llm/engine/cuda_graph_runner.py) | 请求调度（Token Budget / Continuous Batching）、Paged KV 与链式 Prefix Cache、GDN 状态槽管理、全步 Decode Graph 与复用 |
| **技术文档与笔记** | [普通推理优化全记录](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md) · [Decode Graph 调用链](docs/integration/DECODE_GRAPH_V1.md) · [模型架构与瓶颈推导](docs/interview/01_MODEL_ARCHITECTURE.md) · [Benchmark 指南](benchmark/README.md) | 路线图、冻结配置、源码级调用链、架构推导与实验归档规范 |

---

## 快速复算与运行

### 1. 零 GPU 一键复算首页三引擎对比数据

仓库已归档全部逐 token 原始时间戳，仅需 Python 3 即可独立重算对比表：

```bash
python3 experiments/token_rush_ordinary_inference/analyze.py \
  results/shared_w4/20261130_token_rush_ordinary_inference
```

### 2. RTX 5090 编译 CUDA 扩展与运行 27B 冻结验收

```bash
# 编译自定义 INT4 GEMV/GEMM 与无损打包 LM Head 扩展（SM120）
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 python setup_int4.py build_ext --inplace

# 编译可选的 SM120 Inline PTX Paged K8 Attention 扩展
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 python setup_int4.py --paged-k8-only build_ext --inplace

# 运行三引擎同权对照与 510 步逐位验收（路径替换为本机模型与固定 Prompt）
bash experiments/token_rush_ordinary_inference/run_gpu.sh \
  /path/to/repo \
  /path/to/shared-w4-awq-checkpoint \
  /path/to/fixed_prompt.pt \
  results/shared_w4/20261129_decode_attention_exact_norm/integrated/mini.json \
  --paged-output-gate --inplace-gdn-state
```

### 3. 本地快速体验基础 Serving 引擎（Qwen2.5 路径）

```bash
python -m pip install -e .
python run.py \
  --model /path/to/Qwen2.5-0.5B-Instruct \
  --device cpu --max-new-tokens 32 \
  --prompt "解释一下 CUDA Graph 如何降低 Decode 延迟"
```

---

## 致谢与来源说明

- 优化方法论与部分算子基线对照参考了 [Token Rush](https://github.com/zyhector/token-rush)。
- 混合文本模型参考数学约定与上游开源许可声明详见 [THIRD_PARTY_NOTICES.integration.md](THIRD_PARTY_NOTICES.integration.md)。
