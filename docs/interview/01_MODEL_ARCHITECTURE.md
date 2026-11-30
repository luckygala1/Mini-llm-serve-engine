# 01 · 模型架构与性能瓶颈推导

> 面试主线第一讲：先从模型结构提出可验证的性能假设，再用 Nsight Systems / CUDA kernel 数据确认或推翻假设。不要把架构推导当成 Profile 结论。

## 1. 我们优化的对象

当前项目主路径是 Qwen3.5-27B 的文本模型实现，代码位于 `src/mini_llm/models/qwen3_5/`。仓库配置解析器读取 checkpoint 的 `text_config`，并显式检查模型类型、层类型、Attention head 配置、GDN head 配置和 RoPE 参数。

本地实现要求的架构字段包括：

| 维度 | 配置字段 | 用途 |
|---|---|---|
| 隐藏维度 | `hidden_size` | Decoder 主干宽度 |
| MLP 中间维度 | `intermediate_size` | Gate / Up / Down 投影尺寸 |
| 层数 | `num_hidden_layers` | Decoder 深度 |
| Attention 头 | `num_attention_heads` | Full Attention Query heads |
| KV 头 | `num_key_value_heads` | GQA 的 K/V heads |
| Attention head dim | `head_dim` | 单个 Q/K/V head 宽度 |
| 层类型 | `layer_types` | 区分 full_attention / linear_attention |
| GDN 头配置 | `linear_num_key_heads`、`linear_num_value_heads` | Recurrent 计算的 head 组织 |
| GDN head dim | `linear_key_head_dim`、`linear_value_head_dim` | GDN 状态和投影尺寸 |
| 卷积窗口 | `linear_conv_kernel_dim` | GDN causal convolution 状态宽度 |

**面试准备要求：**展示实际 checkpoint 的 `config.json`，现场从 `layer_types` 统计两类层数。不要仅凭模型名称推断层数或层排列；仓库的 `Qwen35Config.from_path()` 是当前实现读取配置的入口。

源码：
- [配置解析](../../src/mini_llm/models/qwen3_5/config.py)
- [混合模型实现](../../src/mini_llm/models/qwen3_5/model.py)
- [GDN 数学与后端适配](../../src/mini_llm/models/qwen3_5/ops.py)

## 2. 两种历史状态意味着两种执行路径

### Full Attention

Full Attention 维护随序列长度增长的 KV Cache。Decode 每一步需要将新 K/V 写入对应物理 slot，并根据 Block Table 读取历史 K/V，随后执行 Attention。

因此需要关注：
- KV Cache 的容量和布局；
- block table / slot mapping；
- gather 或直接分页读取；
- GQA head 映射；
- Attention 核心计算随上下文长度的变化。

### Gated DeltaNet（GDN）

GDN 使用 recurrent state 和 convolution state 保存历史信息，不为每个历史 token 保留与 Full Attention 相同形式的 K/V 序列。

单步执行涉及：
- QKV / Z / A / B 投影；
- causal convolution 和状态更新；
- Gated Delta Rule recurrent update；
- gated RMSNorm；
- output projection。

状态大小不随上下文长度线性增长，但每步仍有状态读写、投影和多个算子边界。**“状态固定”不等于“没有访存成本”。**

源码中的执行入口：
- `GatedDeltaNet.forward()`： [model.py](../../src/mini_llm/models/qwen3_5/model.py)
- `conv_forward()` / `delta_forward()`： [ops.py](../../src/mini_llm/models/qwen3_5/ops.py)

## 3. MLP 为什么是 Decode 的重点候选

SwiGLU MLP 的数学结构：

```text
G = Gate(X)
U = Up(X)
H = SiLU(G) * U
Y = Down(H)
```

Gate 和 Up 共享输入 X；Down 消费门控后的 H。对单 token Decode，投影输入行数很小，而权重矩阵较大，因此适合检查是否受权重读取、INT4 解包、量化参数加载、归约或 launch 开销限制。

不要只凭参数量判断它一定是最慢模块。最终优先级由完整 Decode Profile 决定。

## 4. Prefill 与 Decode 的计算形态不同

| 阶段 | 线性层常见形态 | 主要关注点 |
|---|---|---|
| Prefill | 多行输入，共享权重，接近 GEMM | Tile、权重跨行复用、矩阵计算吞吐、临时反量化成本 |
| Decode | 单行或小 batch，接近 GEMV | 权重流量、INT4 解包、线程布局、归约、launch 与同步 |

这解释了项目为什么分别保留：
- Decode：Group-128 INT4 GEMV、W4 / Vec4 和 shape dispatch；
- Prefill：Ordered GEMM、BM16/BM32/BM64 路由，以及显式可选 Tensor Core 实验路径。

## 5. 从架构假设到 Profile 证据

面试时把以下三类内容明确区分：

1. **架构假设**：例如单 token 大矩阵投影可能受权重流量限制；GDN 可能受状态读写和小算子边界影响；长上下文 Full Attention 可能受 KV 读取影响。
2. **Profile 证据**：Nsight Systems 中实际 kernel 时间、调用次数、GPU 间隙、Memcpy、Graph node 和不同上下文长度的变化。
3. **优化结论**：只有经过 kernel A/B 和完整模型 AB/BA 验证，才将假设升级为已确认瓶颈和有效优化。

不要将以下说法混为一谈：
- Kernel 累计时间不等于端到端墙钟时间；多 stream 可能重叠。
- GDN 层数占比不等于参数量或耗时占比。
- INT4 理论权重大小不等于实际 DRAM 读取量；还受到元数据、L2 命中和执行路径影响。
- Decode TPOT 领先不等于 TTFT / E2E 领先。

## 6. 本项目后续章节顺序

1. [01 模型架构与瓶颈推导](01_MODEL_ARCHITECTURE.md)
2. 02 原始 Nsight Systems：从时间线定位 Decode GEMV 热点
3. 03 INT4 Group-128 GEMV：Warp Reduce → 首版 Group128 → Thread Fold4
4. 04 W4 / Vec4：线程几何与向量化访存
5. 05 Kernel Fusion：MLP、Norm、GDN Conv
6. 06 Prefill GEMM：Ordered GEMM 与 Tile 路由
7. 07 Attention / KV：QK 准备、Paged KV、K8 和状态写回
8. 08 完整模型与 vLLM / SGLang 性能对照

## 7. 本章面试检查题

- 为什么混合 Attention/GDN 模型需要两类不同的历史状态管理？
- 为什么单 token Decode 的线性层接近 GEMV，而 Prefill 更适合 GEMM？
- 为什么“INT4 将权重压缩四倍”不能直接推导出 Decode 延迟降低四倍？
- GDN 状态固定，为什么仍可能存在状态访存瓶颈？
- 架构推导出的性能假设，如何用 Nsight Systems 证实或推翻？
