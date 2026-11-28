# RTX 5090 · Gate/up 权重读布局

使用 `ada5a3b72365aae9b555498d69f2bec413e5ec61` 对应的 Shared-W4 路径。RTX 5090 SM120、驱动 610.57.04、PyTorch 2.13.0+cu132。

## 同卡读取对照

[上一轮实测](../20261128_decode_paired_down/SUMMARY.md)显示，最新 2048 输入 Decode 中，64 次 gate/up GEMV 累计 4.228 ms。将该权重的 INT4 紧凑字节和 BF16 scale 除以时间，得到约 1,391 GB/s。相同算法计算的 down 和 BF16 LM Head 分别为 1,295 和 1,563 GB/s。

独立读取测试以 Triton 读取 256、512、1024 MiB 的连续 int32 工作集，每个 CTA 写一个轻量校验和。每档 7 次 CUDA Event 批次，每批 32 次 Replay，抽样校验和正确。三档的最高逻辑吞吐分别为 1,678.39、1,690.05、1,697.25 GB/s。这一对照衡量可观察到的逻辑读取量，未采集 DRAM 硬件计数。与连续读取测试的差距用于排序候选，包含布局、解包、累加以及缓存等多种影响，无法单独归因。

## 真实权重 A/B

固定 gate/up 堆叠形状 34816 × 5120，轮换九层真实 INT4 权重。基线每个 128-thread CTA 共用激活并独立读取两行。两个候选把每个 lane 的两个 16 位权重片段放在一起。相邻行候选保持原行映射，配对 gate/up 候选改为每个 CTA 使用同一通道的 gate 与 up。各行仍独立按原顺序累加和写回。

| 方案 | CUDA Event 中位延迟 | 配对中位降幅 | 更快配对 |
|---|---:|---:|---:|
| 双行 CTA | 58.664 µs | — | — |
| 相邻行 32 位读取 | 56.425 µs | 3.84% | 12/12 |
| 对应 gate/up 行 32 位读取 | 58.639 µs | −0.01% | 5/12 |

九层 FP32 输出逐位一致，改变输入后的 Graph Replay 也一致，BF16 差异元素数为 0。基线和相邻行版本均为 40 个寄存器，gate/up 对应行版本为 42 个寄存器，三者均 1 barrier、零 spill。是否因为更少的加载指令或更合适的地址排布而加速，仍属待验证假设。

复现时将 `probe_kernel.patch` 应用到基线的 `int4_gemv_group128.cu`，将副本命名为 `gateup.cu`，再运行 `probe.py`。实际编译产物和 CUDA 源码哈希记录在 `probe.json`。

## 27B 稳态 Decode 配对

同一个模型进程、同一权重、同一 prompt 和现有 down 成对读取，两个 Graph 只切换 64 组 gate/up 的权重读布局。各档四组 AB/BA、256 输出，记录第 33 至 240 个 CPU 可见输出之间的 207 步。两臂均保留相同的旧、新 packed gate/up 权重，候选实验多留 5.3125 GiB，Prefill 使用原布局。

| Prompt | 原 TPOT | 相邻行候选 TPOT | 配对中位降幅 | 更快配对 |
|---|---:|---:|---:|---:|
| 128 token | 14.6328 ms | 14.4158 ms | 1.41% | 4/4 |
| 2048 token | 17.2951 ms | 17.0425 ms | 1.44% | 4/4 |

两档共 78 份 Decode logits 全部有限、逐位一致。正式请求的 256 个输出全部与上一轮及历史 vLLM 基线一致。每次测量 0 Capture、1 Reuse、255 Replay。Eager 回退仅出现在 Prefill（短档 1 次、长档 16 次）。INT4 Reference 0 次，KV、GDN 与活跃 Graph 检查全部通过。

## 单份权重集成与外部引擎对照

`--paired-gate-up` 在 128 个 gate/up 投影的加载阶段各自交错相邻行，然后沿用原堆叠逻辑。Prefill ordered GEMM 和 Decode GEMV 共享一份 packed 权重。构建通过，定向 CUDA 测试 46 通过、0 跳过。四份真实 gate 权重在 2、16、48、49、96、97、128、129 行的 Prefill GEMM 全部逐位一致。该 GEMM 微基准的八档延迟增幅为 0.29%–3.04%，128 行增幅 0.32%。这组数字只覆盖单算子，整机 TTFT 变化待配对测量。

单份权重的 27B 诊断通过，每档三次稳态请求全部 256 个输出与历史 Mini / vLLM 一致。每次 255 Replay、1 Reuse、无 Decode 路径回退。PyTorch 峰值已分配显存分别为 17.266 / 17.383 GiB。

| Prompt | Mini 稳态 TPOT（3 次） | Mini 中位 tok/s | vLLM 0.34.0 | SGLang 0.5.23 |
|---|---|---:|---:|---:|
| 128 token | 14.2719 / 14.4846 / 14.3858 ms | 69.51 | 78.00 | 89.75 |
| 2048 token | 16.9000 / 17.0314 / 17.0346 ms | 58.72 | 77.56 | 89.22，续文有分叉 |

外部引擎采用同 checkpoint、prompt、greedy 和 CPU 可见输出区间的历史独立测试。请参阅 [基线报告](../20261128_raw_decode_baseline/SUMMARY.md)。与该历史 Mini 基线的 16.3035 / 19.4876 ms 相比，当前中位 TPOT 分别低 11.76% / 12.60%。跨版本累计对照来自独立运行，本轮因果收益采用上节配对样本。Mini 当前两档 TPOT 分别为 vLLM 的 1.12×、1.32×。

真实 CLI 第一次运行发现堆叠计数仍匹配旧 kernel 名。修正预期路由后通过复验。入口识别 64 组新 gate/up stack、128 个 gate/up Linear 和 64 个成对 down Linear。六次 20-token 请求输出均一致，每次 19 Replay，预热后的五次均复用 Graph。首次失败保留在 `cli_initial.log`，复验保存于 `cli_retry.json` 与对应日志。
