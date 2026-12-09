# Mini LLM Serve Engine

<p align="center">
  <strong>轻量级大模型推理引擎（Mini-vLLM）与 Qwen3.8-27B 单卡 RTX 5090 INT4 推理优化</strong>
  <br/>
  <em>从 Serving 底座（Paged KV / Prefix Cache / Continuous Batching）到 GPTQ 量化、CUDA C++ / Triton 定制算子与跨请求复用 CUDA Graph</em>
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%205090%20%7C%20SM120-76B900?style=flat-square"/>
  <img alt="Model" src="https://img.shields.io/badge/Model-Qwen3.8--27B%20INT4-informational?style=flat-square"/>
  <img alt="Decode" src="https://img.shields.io/badge/Decode-90.91%20tok%2Fs%20(11.00%20ms)-blue?style=flat-square"/>
  <img alt="vs vLLM" src="https://img.shields.io/badge/TPOT%20vs%20vLLM---15.02%25-brightgreen?style=flat-square"/>
  <img alt="vs SGLang" src="https://img.shields.io/badge/TPOT%20vs%20SGLang---1.85%25-brightgreen?style=flat-square"/>
  <img alt="Parity" src="https://img.shields.io/badge/Logits%20Parity-510%20Steps%20Bitwise%20Exact-orange?style=flat-square"/>
</p>

---

## 核心成果速览

本项目包含两部分递进工程：先实现轻量级 Serving 引擎底座 **Mini-vLLM**（Scheduler、BlockManager、Paged KV Cache、链式 Block Hash Prefix Cache，共享前缀 2.58K Token 场景 TTFT 由 **148.48 ms 降至 50.97 ms，-65.7%**）；再在自研引擎中接入 **Qwen3.8-27B**（16 层 GQA Full Attention + 48 层 Gated DeltaNet，248K 词表），完成单卡 **RTX 5090 (SM120)** 全链路 INT4 Decode 优化（**每步完整执行全部 64 层，无投机解码**）：

- **量化与执行图**：从 BF16 逐层校准并以 **GPTQ+MSE g128** 量化 401 个矩阵（与 BF16 Top-1 一致率 **94.04%**）；将 64 层 Decode、LM Head、Argmax 及 GPU 侧状态推进捕入跨请求复用 CUDA Graph，首次 Decode 从 **150.61 ms 降至 16.50 ms（-89.0%）**。
- **GEMV 与无损打包 LM Head**：优化 INT4 g128 GEMV（组内代数分解、Warp Shuffle 归约、向量化访存与按形状权重重排）；针对 248K 词表 BF16 LM Head（1.63 ms/步），利用 99.98% 权重指数落在 `[109, 123]` 实现无损指数打包，访存减少 **21.95%**，算子较 PyTorch 提速 **26.5%**（`1.63 → 1.20 ms`）。
- **长上下文分块直读分页 Attention**：按 `Block Table` 直接索引物理 KV 页、消除 Gather 拷贝并融合输出 Sigmoid Gate，同时对齐跨块归一化顺序保证数值一致；单层 Attention 降 **82.8%**（`131.2 → 22.6 µs`），2048 档整机 TPOT 降 **11.9%**。
- **算子融合与 GDN 状态原地更新**：基于 Nsight Systems 节点分析落地 Triton 融合，单步 Graph 节点由 **2,681 降至 793（-70.4%）**；将 48 层 GDN 状态改为原地更新，每步消除 **48 次 / 144 MiB** 设备内拷贝，TPOT 再降 **1.69% / 1.35%**。
- **同权重实测对比**：采用 AB/BA 配对计时并通过 **510 步全词表 BF16 logits 逐位一致（`max_abs_diff = 0`）**校验。RTX 5090 单请求稳态 Decode 由同权重基线 `61.34 / 51.31` 提至 **90.91 / 90.85 tok/s（+48.2% / +77.1%，TPOT 11.00 / 11.01 ms）**；同权重、同输入下，128 / 2048 档 TPOT 较 **vLLM 0.34.0 低 14.71% / 15.02%**，较 **SGLang 0.5.23 低 1.31% / 1.85%**。

---

## 性能基准（RTX 5090 · SM120）

### 1. 同卡同权重三引擎稳态 Decode 对照

**实验环境与口径**：NVIDIA GeForce RTX 5090（SM120，Driver `610.57.04`）、PyTorch `2.13.0+cu132`、vLLM `0.34.0`、SGLang `0.5.23`。三引擎加载同一份经 SHA256 校验的公共 **Qwen3.8-27B Shared-W4 g128** 4-bit 权重、相同输入 Token IDs、BF16 KV，单请求 Greedy 生成 256 token，关闭 Prefix Cache、无投机解码。每档顺序运行 3 次取中位数，稳态 Decode 统一取 CPU 可见第 `#33–#240` 输出间的 207 个间隔。

| 输入长度 | 引擎 | 稳态 Decode ↑（tok/s） | 稳态 TPOT ↓（ms） | 相对 TPOT 变化 | 256-token 续文一致性 |
| ---: | --- | ---: | ---: | ---: | --- |
| 128 | **Mini Engine** | **90.91** | **11.00** | 基准 | 三引擎全一致（256/256） |
| 128 | vLLM 0.34.0 | 77.54 | 12.90 | **Mini 低 14.71%** | 一致（256/256） |
| 128 | SGLang 0.5.23 | 89.72 | 11.15 | **Mini 低 1.31%** | 一致（256/256） |
| 2048 | **Mini Engine** | **90.85** | **11.01** | 基准 | 与 vLLM 全一致（256/256） |
| 2048 | vLLM 0.34.0 | 77.21 | 12.95 | **Mini 低 15.02%** | 一致（256/256） |
| 2048 | SGLang 0.5.23 | 89.17 | 11.21 | **Mini 低 1.85%** | 第 47 / 21 / 21 步分叉\* |

*\*注：SGLang 为兼容 48 层 GDN 的 96 列投影使用了进程内 Marlin `N=96→128` 零填充适配（[sglang_pad.py](results/shared_w4/20261129_decode_same_batch/sglang_pad.py)），2048 档三次运行分别在第 47、21、21 个输出与 Mini / vLLM 产生分叉。完整逐次计时与校验报告见 [冻结验收报告](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) 与 [comparison.json](results/shared_w4/20261130_token_rush_ordinary_inference/comparison.json)。*

### 2. Decode 吞吐演进：从 51.31 到 90.85 tok/s

![同权重下六个里程碑版本的稳态 Decode 速率：128-token 输入由 61.34 提升至 90.91 tok/s，2048-token 输入由 51.31 提升至 90.85 tok/s。](assets/readme/decode-progress.png)

> 在前期自量化 **GPTQ+MSE g128**（401 个矩阵，与 BF16 Top-1 一致率 **94.04%**）路线上，配合 INT4 g128 GEMV 升级（代数分解 + 向量化访存 + Warp Shuffle）与 Norm 融合，单请求稳态 TPOT 由 **27.80 ms 降至 15.76 ms（1.76×，-43.20%，8/8 轮更快）**，详见 [GPTQ 累计验收报告](results/vec4_stack/20261125_878854c/SUMMARY.md)。

---

## 系统架构与瓶颈建模

### Qwen3.8-27B 混合架构特征与单卡约束

Qwen3.8-27B（实现位于 `src/mini_llm/models/qwen3_5/`）采用 **64 层异构 Decoder**：

| 维度 | 配置 | Decode 推理优化含义 |
| --- | --- | --- |
| 主干与 MLP | `hidden=5120`, `intermediate=17408`, SwiGLU | 单 token Decode 为典型 **Memory-Bound GEMV**，64 层 Gate/Up + Down 构成最大权重访存大头 |
| 16 层 Full Attention | `24 Q / 4 KV`（6:1 GQA），`head_dim=256`，`partial_rotary=64` | 维护随序列增长的 **BF16 Paged KV Cache**（每 token 64 KiB），长上下文读取与 Q/K 准备易成瓶颈 |
| 48 层 Gated DeltaNet | Causal Conv1d + Gated Delta Rule 递归状态 | 状态大小固定（每层 **3 MiB FP32** 递归状态），但存在频繁状态拷贝与大量小算子边界 |
| 词表输出头 | `vocab_size=248,320` 稠密 BF16 LM Head（2.54 GB） | 单次执行需读取 2.54 GB 权重，未优化前单算子即占 **1.63 ms/token** |

### 引擎分层架构

```mermaid
flowchart TB
    subgraph L1["Serving 引擎层（Mini-vLLM 底座）"]
        A["LLMEngine & Sampler"] --> B["Scheduler（Token Budget / Continuous Batching）"]
        B --> C["BlockManager & KVCacheManager（分页 KV + 链式 Block Hash Prefix Cache）"]
        B --> D["GDNStateManager（请求独占 Conv / FP32 Recurrent 状态槽）"]
    end

    subgraph L2["执行调度层（HybridModelRunner）"]
        F["DecodeGraphSession（全链路 CUDA Graph + 跨请求复用）<br/>64 层前向 → Packed LM Head → Argmax → GPU 侧 Token/Position/Slot 推进"]
    end

    subgraph L3["底层定制算子层（CUDA C++ / Triton）"]
        G["CUDA C++ INT4 g128 GEMV<br/>代数分解 · Warp Shuffle · 向量化访存 · 按形状权重重排"]
        H["CUDA C++ 无损指数打包 BF16 LM Head<br/>8-bit 尾数 + 4-bit 指数流 + 逃逸表"]
        I["分块直读分页 Attention Decode<br/>按 Block Table 直读物理 KV 页 + 融合 Sigmoid Gate"]
        J["Triton 融合算子 & 状态优化<br/>Q/K Norm+RoPE+分页 KV 直写 · Residual+RMSNorm · GDN ConvPack · GDN 状态原地更新"]
    end

    L1 --> F
    F --> G
    F --> H
    F --> I
    F --> J
```

---

## Profiling 驱动的 Decode 优化拆解

整体优化遵循数据驱动闭环：**Nsight Systems 采集真实 Graph Replay 时间线 → 按硬件热点排序 → 单算子隔离微基准 + 逐位数值校验 → 整机 AB/BA 交替配对验收 → 刷新时间线进入下一轮**。

### 1. 量化与跨请求复用 CUDA Graph

- **GPTQ+MSE g128 自量化**：在自研引擎中接入 Qwen3.8-27B，从 BF16 权重逐层校准并量化 401 个矩阵，与 BF16 基准的 Top-1 一致率达 **94.04%**。
- **全链路 CUDA Graph + 跨请求复用（[cuda_graph_runner.py](src/mini_llm/engine/cuda_graph_runner.py)）**：
  - 将 64 层 Decode 前向、LM Head、Greedy Argmax、GPU 侧 Token Feedback 与 Position / KV Slot 推进整体捕获为单张 Graph，消除 Python 调度与每步核函数启动开销。
  - 实现单槽位跨请求复用，消除每个新请求的冷捕获开销，首次 Decode 延迟由 **150.61 ms 降至 16.50 ms（-89.0%）**。

### 2. INT4 Group-128 GEMV 与无损指数打包 BF16 LM Head

- **INT4 g128 GEMV 逐级优化（[int4_gemv_group128.cu](csrc/optimized/int4_gemv_group128.cu)）**：
  - **组内代数分解 + Warp Shuffle 归约 + 向量化访存**：将 `∑(q·scale + min)·x` 改写为 `scale·∑(q·x) + min·∑x`，每个 lane 折叠本地 4 元素后再统一执行单次 `__shfl_down_sync` 归约；通过 `uint16_t` 权重读与 `ushort4` 激活读合并访存指令，自量化 GPTQ 路线上将稳态 TPOT 从 **27.80 ms 降至 15.76 ms（-43.2%）**。
  - **按形状权重重排（Prefill / Decode 共用单份显存）**：合并 MLP Gate/Up（`34816×5120`）采用相邻双行合并 32-bit 读并复用激活 `x`；MLP Down（`5120×17408`）按同一行相邻两轮权重交错打包并固定 17 对循环消除奇偶分支（单算子 `32.25 → 30.56 µs`，-5.25%，整机再降 **1.10% / 1.23%**）；GDN QKV / Z / Out 分别采用 `gdn_lane_pair` 与 `gdn_lane` 布局保持逐位一致并降低访存延迟。
- **无损指数打包 BF16 LM Head（[bf16_lm_head_packed.cu](csrc/optimized/bf16_lm_head_packed.cu)）**：
  - `248,320 × 5,120` 稠密 BF16 LM Head（2.54 GB）单次前向占 **1.629 ms**。统计真实权重分布发现，**99.98%** 的权重指数落在 `[109, 123]` 仅 15 个值内。
  - 将 `sign + 7-bit mantissa` 打包为 8-bit 连续流、常见指数编码为 4-bit 流，编码 `15` 作为逃逸标志查 128 元素分组侧表，**100% 无损逐位还原原始 BF16 权重**。
  - 权重访存直接减少 **21.95%**（`2.54 GB → 1.98 GB`）；单算子较 PyTorch 提速 **26.5%**（`1.629 → 1.197 ms`），整机 128 / 2048 档 TPOT 分别下降 **2.62% / 2.56%**。

### 3. 长上下文 Attention：分块直读分页解码 + 融合门控

- **核心问题**：2048 输入下 16 层变长 SDPA + KV Gather 累计耗时达 **2.66 ms/步**，导致长上下文单步明显慢于短上下文。
- **底层实现（[paged_attention_k8.cu](csrc/optimized/paged_attention_k8.cu) · [paged_k8.py](src/mini_llm/attention/paged_k8.py)）**：
  - 针对 GQA `4 KV × 6 Q`、`head_dim=256`、`16-token/page` 结构，实现分块直读的分页 Attention Decode 算子，按 `Block Table` 直接索引非连续物理 KV 页，彻底消除 KV Gather 与中间拷贝，按 128-token tile 分块并行计算 `QK` 与 `PV`。
  - **跨块数值对齐与门控融合**：在 Triton `merge_tiles` 中对齐跨块归约的尾块归一化舍入顺序，保证长序列固定续文全词表 logits 逐位一致；将后置 BF16 Sigmoid Gate 直接融进归约写回，额外消除 **32 个 GPU 节点**。
- **实测收益**：单层长上下文 Attention 延迟从 `131.23 → 22.55 µs`（**-82.8%**），16 层累计从 `2.12 → 0.57 ms`；2048 档整机 TPOT 从 **`14.21 → 12.52 ms`（-11.9%，4/4 胜）**，门控融合另降 **0.51%**。

### 4. Triton 算子融合链与 GDN 状态原地更新（Graph 节点 `2,681 → 793`）

- **48 层 GDN 状态原地更新（[gdn_inplace_state.py](src/mini_llm/ops/gdn_inplace_state.py)）**：
  - 将 48 层 GDN 递归状态的输入与输出指针复用至同一预分配 FP32 缓冲区，实现原地更新，避免每步状态回写时的设备内复制。
  - 每步消除 **48 次、单次 3 MiB、合计 144 MiB** 的 D2D 拷贝，单层延迟降 **37.61%**，整机 128 / 2048 档 TPOT 再降 **1.69% / 1.35%**（6/6 胜）。
- **基于 Nsight 节点分析的 Triton 算子融合链**：

| 融合阶段 | Nsight 定位热点 | 底层实现关键点 | 短档节点变化 / 步 | 微基准收益 | 整机 TPOT 收益（128 / 2048） | 证据报告 |
| --- | --- | --- | --- | ---: | ---: | --- |
| **GDN Conv + 布局融合** | 48 次 QKV/Z 转换 + 96 次 Q/K 头展开拷贝 | 在 4 阶 Causal Conv 内直接写出 recurrence 目标布局 | `-144`（1753→1609） | **-70.1%**（213→63.8 µs） | **-1.41% / -1.45%**（6/6） | [报告](results/shared_w4/20261129_decode_gdn_conv_pack/SUMMARY.md) |
| **Attention QKV 准备融合** | 16 层 QKV 准备与门控占 528+48 节点 | 融合 Norm 运算、Partial RoPE 与连续 Q/K/V/gate 写出，消除重排拷贝 | `-352`（1609→1257） | **-64.3%**（591→211 µs） | **-4.28% / -4.21%**（6/6） | [报告](results/shared_w4/20261129_decode_attention_prepare/SUMMARY.md) |
| **Residual + RMSNorm 融合** | 128 组投影转换 + 残差加 + RMSNorm | 单 kernel 保留两次 BF16 舍入点，双路输出残差与归一化输入 | `-256`（1257→1001） | **-45.8%**（348→189 µs） | **-1.58% / -1.56%**（6/6） | [报告](results/shared_w4/20261129_decode_residual_norm/SUMMARY.md) |
| **精确 Q/K 归约融合** | 剩余 16 层 Q/K 统计准备占 192 节点 | 在 Triton 内显式复现 PyTorch Q(32-lane)/K(64-lane) 降序归约树 | `-176`（1001→825） | **-90.2%**（212→20.7 µs） | **-2.34% / -2.27%**（6/6） | [报告](results/shared_w4/20261129_decode_attention_exact_norm/SUMMARY.md) |
| **分页 KV 物理槽直写** | 16 层 × 2 次独立 `index_copy_` | 准备 kernel 读取 GPU `slot_mapping` 直写物理分页缓存，消除中间 K/V 张量 | `-32`（825→793） | **-70.5%**（69.7→20.6 µs） | **-0.65% / -0.68%**（6/6） | [报告](results/shared_w4/20261130_attention_direct_paged_kv/SUMMARY.md) |
| **最终三项联合验收** | KV 直写 + Attention 门控 + GDN 原地更新 | 同进程 6 组 AB/BA 交替开关 + 510 步全词表 BF16 logits 逐位校验 | 短档 **793** / 长档 **825**，D2D 拷贝 **0** | — | **-2.31% / -2.66%**（12/12 胜，0 误差） | [报告](results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) |

---

## 核心源码与文档导航

| 模块类别 | 关键文件 | 核心职责 |
| --- | --- | --- |
| **CUDA C++ 算子** | [int4_gemv_group128.cu](csrc/optimized/int4_gemv_group128.cu) · [bf16_lm_head_packed.cu](csrc/optimized/bf16_lm_head_packed.cu) · [paged_attention_k8.cu](csrc/optimized/paged_attention_k8.cu) | INT4 g128 GEMV 簇、无损指数打包 BF16 LM Head、分块直读分页 Attention Decode |
| **Triton 融合算子** | [attention_decode_prepare.py](src/mini_llm/ops/attention_decode_prepare.py) · [residual_norm.py](src/mini_llm/ops/residual_norm.py) · [gdn_conv_pack.py](src/mini_llm/ops/gdn_conv_pack.py) · [gdn_inplace_state.py](src/mini_llm/ops/gdn_inplace_state.py) | 精确归约 Q/K 准备+RoPE+分页 KV 直写、Residual+RMSNorm、GDN ConvPack、GDN 状态原地更新 |
| **Attention 后端** | [paged_k8.py](src/mini_llm/attention/paged_k8.py) · [graph_paged.py](src/mini_llm/attention/graph_paged.py) · [fused_gather.py](src/mini_llm/attention/fused_gather.py) | 分块分页 Attention 跨块归约与融合 Sigmoid Gate、CUDA Graph 兼容分页注意力后端 |
| **Serving 引擎与图执行** | [llm_engine.py](src/mini_llm/engine/llm_engine.py) · [scheduler.py](src/mini_llm/engine/scheduler.py) · [block_manager.py](src/mini_llm/engine/block_manager.py) · [gdn_state_manager.py](src/mini_llm/engine/gdn_state_manager.py) · [cuda_graph_runner.py](src/mini_llm/engine/cuda_graph_runner.py) | 请求调度（Token Budget / Continuous Batching）、Paged KV 与链式 Prefix Cache、GDN 状态槽管理、全步 Decode Graph 与复用 |
| **技术文档与笔记** | [Decode 优化全记录](docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md) · [Decode Graph 调用链](docs/integration/DECODE_GRAPH_V1.md) · [模型架构与瓶颈推导](docs/interview/01_MODEL_ARCHITECTURE.md) · [Benchmark 指南](benchmark/README.md) | 路线图、冻结配置、源码级调用链、架构推导与实验归档规范 |

---

## 快速复算与运行

### 1. 零 GPU 一键复算首页三引擎对比数据

仓库已归档全部逐 token 原始时间戳，仅需 Python 3 即可独立重算对比表：

```bash
python3 experiments/token_rush_ordinary_inference/analyze.py \
  results/shared_w4/20261130_token_rush_ordinary_inference
```

### 2. RTX 5090 编译 CUDA 扩展与运行 Qwen3.8-27B 冻结验收

```bash
# 编译自定义 INT4 GEMV 与无损打包 LM Head 扩展（SM120）
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 python setup_int4.py build_ext --inplace

# 编译可选的 SM120 分页 Attention Decode 扩展
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 python setup_int4.py --paged-k8-only build_ext --inplace

# 运行三引擎同权对照与 510 步逐位验收（路径替换为本机模型与固定 Prompt）
bash experiments/token_rush_ordinary_inference/run_gpu.sh \
  /path/to/repo \
  /path/to/shared-w4-checkpoint \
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

## 开源许可说明

- 混合文本模型参考数学约定与上游开源许可声明详见 [THIRD_PARTY_NOTICES.integration.md](THIRD_PARTY_NOTICES.integration.md)。
