# RTX 5090 · 分块 BF16 概率与直接分页 Decode

基线 `4a3a5e61dde345edf703c236043fb72f797754f3`，RTX 5090、驱动 610.57.04、PyTorch 2.13.0+cu132。沿用同一公共 27B AWQ 权重、相同 128 / 2048 token prompts、BF16 KV 和固定稳态边界。上一轮 Compact KV 之后，2048 档 16 次 SDPA 的 GPU 累计时间仍为 2.657 ms。

## 定位参考的舍入行为

实测 GPU 符号为 CUTLASS BF16 32 × 128。安装的 PyTorch Git SHA 为 `cf30153c4c131c8164ee7798e5022d810682e2cb`。对应源文件显示，QK 的共享状态按 key tile 更新 running maximum 与分母，并将每 tile 的指数权重交给第二次 GEMM。输出的跨 tile 归一化和累加独立于该转换。实验验证了 128-key 分块和 P×V 前的 BF16 转换对数值最关键。没有从源码假定剩余 FP32 归约顺序完全相同。[SDPA kernel](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L840) · [输出归一化](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/epilogue/epilogue_rescale_output.h#L131)

两档分别取 16 层 × 4 步（#2、#9、#21、#25），每档 393,216 个 BF16 输出值。记录实际 Graph Q/K/V 和有效页，确认重算现有 SDPA 与图输出逐位一致。下表是相对现有输出的不同元素数。

| 算术对照 | 128 输入 | 2048 输入 |
|---|---:|---:|
| 原 Split Paged（FP32 指数权重） | 60,964 | 61,471 |
| PyTorch 模拟，128 key、FP32 权重 | 60,971 | 61,489 |
| PyTorch 模拟，64 key、BF16 权重 | 10,137 | 13,523 |
| PyTorch 模拟，128 key、BF16 权重 | **269** | **571** |
| PyTorch 模拟，256 key、BF16 权重 | 6,744 | 10,956 |
| 三段式直接分页候选 | 351 | 684 |

三段式候选按物理页并行计算 QK，然后用截至当前 tile 的最大值计算指数权重、转为 BF16 后执行 P×V，最后合并 FP32 局部结果。长档相对现有 SDPA 的单层最大 relative L2 为 **0.0244%**，最大绝对误差 **0.0625**。旧 Split Paged 对现有输出的最大 relative L2 为 0.1598%。完整逐样本数据见 `rounding.json` 和 `tiled.json`。

## 单层 CUDA Graph 性能

固定真实输出 #21 的第一层 Q/K/V，每个变体 10 轮 CUDA Event，每轮 100 次 Replay。用当轮正式使用的 Attention 路径比较。

| 方案 | 128 输入中位 | 2048 输入中位 |
|---|---:|---:|
| 当前路径（短档 fused gather，长档 Compact KV） | 47.13 µs | 178.29 µs |
| 原 Split Paged | 12.32 µs | 22.80 µs |
| 三段式直接分页 | 12.33 µs | 12.33 µs |

单层测试重复同一输入，CUDA Event 时间无模型或引擎开销。长档继续以完整输出校验为整机比较前提。

## 27B 正确性和速度

两档固定续文各 39 次 Decode，所有 logits 有限且 Argmax 一致。2048 输入的第 21 个输出维持 15，两个最高 logits 仍并列；旧 Split Paged 在同一步选择 22。数值误差随步波动，最大 relative L2 为短档 16.25%、长档 31.55%，峰值绝对误差分别为 3.71875、14.28125。逐位一致步数两档均为零。

自由生成另先完整跑 256 个输出再开启配对计时。128 输入的全部 ID 与当前 Mini 和历史 vLLM 一致，四组 AB/BA 全部更快。

| 128 输入 | TPOT 中位 | 稳态 tok/s |
|---|---:|---:|
| 当前 Mini | 14.4039 ms | 69.43 |
| 三段式直接分页实验 | 13.7639 ms | 72.65 |
| vLLM 历史同权重 | 12.8213 ms | 78.00 |
| SGLang 历史同权重 | 11.1419 ms | 89.75 |

短档配对中位降幅 **4.54%**，范围 3.55%–5.34%。两臂每请求 255 Replay、1 Reuse、零 Decode fallback 和 INT4 Reference。TPOT 只取第 33–240 个 CPU 可见输出之间的 207 次 Decode。外部引擎来自同权重、同输入的[历史独立对照](../20261128_raw_decode_baseline/SUMMARY.md)。

2048 输入 256 个输出正常完成，首次分叉从上一代的 #21 推迟到 **#175**（参考 token 2830，候选 998）。长档配对计时门槛未通过。该候选保留在实验目录，稳定版对外仍使用已验证的 Compact KV 数据。

复现需要 Git 基线上的 Shared-W4 loader、此前归档的 `paged_split.py` 和 `raw_decode.py`。首轮诊断脚本遗漏新加的基类初始化，修正后通过；失败堆栈与复验日志一并归档。

## 区分当前层误差与历史状态传播

使用 2048 输入和相同强制续文，在第 25 个输出做四路 Graph 对照。每路都是独立 KV/GDN 池，1 Capture、24 Replay、16 个 Prefill chunk。实验将同一层的新 K/V 用完全相同的值写入，用 GPU 位置谓词选择参考或候选输出。当前步候选臂在 #25 之前的 logits 与全参考逐位一致，历史候选臂在 #25 之前与全候选逐位一致。此诊断同时计算两路 Attention，未用于正式计时。

| #25 的用法 | Logits 最大绝对误差 | Relative L2 | Argmax |
|---|---:|---:|---:|
| 仅 #25 用候选 | 6.0703125 | 18.08% | 15 |
| 仅 #25 之前用候选 | 12.48046875 | 28.93% | 15 |
| 所有步用候选 | 14.28125 | 31.55% | 15 |

单步路径与历史状态都能放大误差。把当步切回 SDPA，历史候选产生的状态仍可带来较大差异。该夹断没有分别量化 KV 与 GDN 的贡献。下一轮对长档门槛的改进需要更精确地复现参考 tile 的归约与归一化，再做同一历史下的 #175 与完整自由生成验证。
