# RTX 5090 · Compact KV Gather + SDPA

基线为 `b78a5d424b570fe93c6367ca2a6a6556d2216f77`，RTX 5090 SM120、驱动 610.57.04、PyTorch 2.13.0+cu132。使用同一个已校验 SHA256 的 27B AWQ 权重和已归档的 128 / 2048 token prompts。上一轮 2048 输入档的 GPU 时间线中，16 层 SDPA 与 KV gather 合计约 3.006 ms。

## 相同 Q/K/V 的逐层证据

两档各取输出 #2、#9、#21、#25，记录原 CUDA Graph 的真实 Q/K/V 和有效 KV 页。每档 16 层 × 4 步，合计 128 个样本。Replay 后恢复比较所需的有效长度；缓存中刚写入的 K/V 与图输入逐位一致，重新计算的现有 SDPA 输出与图输出逐位一致。FP64 对照仅使用同一物理页内的有效位置，计算标准缩放、softmax 与值加权后舍入至 BF16。

| 方案 | 与现有 SDPA 逐位一致 | 128 输入对 FP64 舍入的最大相对 L2 | 2048 输入对 FP64 舍入的最大相对 L2 |
|---|---:|---:|---:|
| Fused gather + SDPA | 128/128 | 0.2470% | 0.1598% |
| 直接 Split Paged | 0/128 | 0.0111% | 0.0327% |
| 2、3 或 6 query 行的 Compact KV | 各 128/128 | 0.2470% | 0.1598% |

直接 Split Paged 更贴近逐层 FP64 对照。此前固定续文在 #21 出现 Argmax 变化，说明一味以既有 BF16 输出或 FP64 单层误差评价整机都不充分。与 FP64 对照的差异来源仍需逐层验证中间算术，当前结论覆盖输出端。

Compact KV 将共享同一个 KV 头的 query 头排列为互相独立的 query 行。6 行版本将 gather 输出从 24 个 head 缩到 4 个 head，仍调用原 mask 下的 SDPA。两档分别在 #21、第一个 Attention 层的真实输入上，做 10 轮轮换顺序的 CUDA Event 微基准，每轮 100 次 Replay。

| 方案 | 128 输入中位 / 配对降幅 | 2048 输入中位 / 配对降幅 |
|---|---:|---:|
| Fused gather + SDPA | 41.000 µs / — | 194.581 µs / — |
| Split Paged | 10.280 µs / 74.93% | 22.857 µs / 88.25% |
| Compact KV 2 行 | 40.997 µs / 0.01% | 184.667 µs / 5.08% |
| Compact KV 3 行 | 40.985 µs / 0.04% | 182.319 µs / 6.28% |
| Compact KV 6 行 | 39.203 µs / 4.39% | 178.321 µs / 8.36% |

各档 6 行候选 10/10 更快。源数据是 `attention_local.json`。复现脚本 `attention_local.py` 需导入 [已归档的分页候选](../20261128_raw_decode_baseline/paged_split.py)。所有表格的单层时延来自实际 Replay；逐层数值检查与整机 TPOT 计时独立。

## 27B 稳态 Decode 配对

同一模型权重进程，独立的 KV、GDN 和 Graph 池。两条路径只切换 KV 布局，每档 4 对 AB/BA，greedy 256 输出。计时为第 33 至 240 个 CPU 可见输出之间的 207 次 Decode。脚本 `model_ab.py` 使用 `unrestricted_ab.patch`，目的是测两档全部启用时的实际影响。

| 输入 | 原 TPOT | 全档启用 Compact KV | 配对中位降幅 | 更快配对 |
|---|---:|---:|---:|---:|
| 128 token | 14.3840 ms | 14.4324 ms | −0.34% | 1/4 |
| 2048 token | 17.1345 ms | 16.7903 ms | +1.96% | 4/4 |

长档四组降幅 1.51%–2.81%。两档共 78 份完整诊断 logits 有限且逐位一致。所有正式请求各生成 256 个输出，完全匹配历史 Mini 与 vLLM。每个正式请求 255 Replay、1 Reuse、0 Capture，Eager 计数来自 Prefill chunk。KV/GDN/活跃 Graph 清理通过，INT4 Reference 为 0。

短档配对使全档开启方案未达到最初集成门槛；`model.log` 末尾保存了该门槛的断言信息。正式入口依据固定 Graph bucket 容量，只在请求启用 `--compact-kv` 且 bucket 至少 2048 token 时切换。短档继续使用 24 头布局。

## 长桶版本复测与外部对照

CUDA 回归 11 通过、0 跳过。新增检查覆盖 24/144 块容量、非连续 query、跨 KV 块边界、非连续物理 Block ID、NaN 填充、固定输出地址和 K/V 写入。正式单份权重版本每档复测三次，各 256 个输出与历史 Mini 和 vLLM 完全一致。PyTorch 峰值已分配显存为 17.266 / 17.383 GiB。

| 输入 | Mini 稳态 TPOT（3 次） | Mini 中位 tok/s | vLLM 0.34.0 | SGLang 0.5.23 |
|---|---|---:|---:|---:|
| 128 token | 14.4087 / 14.3910 / 14.4295 ms | 69.40 | 78.00 | 89.75 |
| 2048 token | 16.6917 / 16.7702 / 16.7804 ms | 59.63 | 77.56 | 89.22，续文有分叉 |

同 checkpoint、prompt、greedy 和 CPU 可见输出窗口。外部引擎为[历史独立实测](../20261128_raw_decode_baseline/SUMMARY.md)。对比历史 Mini 的 16.3035 / 19.4876 ms，当前累计 TPOT 降幅为 11.62% / 13.94%。当前 TPOT 分别是 vLLM 的 1.12× 和 1.30×。本轮增量用本报告同进程配对样本计算。

正式 2048 输入 CLI 使用 130 块 bucket。六次 20-token 请求全部与历史前缀一致，各 19 Replay 与 16 个 Prefill chunk，五次复用 Graph。首次启动在隔离目录缺少共享 `workload` 模块的搜索路径，补充现有模块路径后通过，首次报错和复验原始日志均已保存。

## 集成后的 GPU 节点

另一个 2048 输入请求仅从第 33 个输出后采集 32 次连续 Replay，完整 256 个 ID 与正式性能请求一致。每次 2361 个 CUDA kernel 节点，GPU kernel 首尾跨度中位 16.656 ms，忙时间并集 16.087 ms，内部间隙 0.568 ms。原始 Nsight 文件保留在开发机 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-compact-profile-r2`，SHA256 和节点统计已归档。

| Kernel 组 | 每步次数 | GPU 累计时间均值 |
|---|---:|---:|
| Gate/up 相邻行 GEMV | 64 | 3.753 ms |
| Attention SDPA | 16 | 2.657 ms |
| MLP Down GEMV | 64 | 2.341 ms |
| BF16 LM Head | 1 | 1.626 ms |
| GDN QKV GEMV | 48 | 1.198 ms |
| Compact KV gather | 16 | 0.122 ms |

在较早的 [down 版本时间线](../20261128_decode_paired_down/SUMMARY.md)里，同一个 SDPA 符号累计 2.656 ms，gather 累计 0.350 ms。新时间线的 gather 网格从 24 × 144 缩为 4 × 144。所有 32 次 Replay 均在每个 SDPA 节点后紧跟一个 direct copy，16 次合计 0.025 ms，符合 grouped SDPA 输出 reshape 的物化。两个时间线之间还有 gate/up 布局变化，紧贴指标参考各自的 kernel 数据，整机收益仍以同进程配对为准。下一轮可以从仍占 2.657 ms 的 SDPA 入手，用相同 Q/K/V 验证快速分页候选能否匹配既有 BF16 舍入。
