# RTX 5090 · GDN Decode Conv 与投影布局融合

同一 RTX 5090 SM120，驱动 610.57.04，PyTorch 2.13.0+cu132。同一公共 27B Shared-W4 AWQ 权重，496 个 INT4 Linear 和 GDN B/A 双流。原始 Graph 时间线中，48 个堆叠 QKV/Z 的 BF16 转换和 96 个 Q/K head 展开拷贝合计约 0.161 ms/步。候选在现有四阶 Conv 内完成这两项准备工作，并将 Q/K/V 直接写入 recurrence 所需布局。Conv 乘加、BF16 舍入、SiLU 与持久状态推进顺序相同。只改初始化后的单 token Decode。

## 算子验证

探针提交 `a725c2be72f45fcc3232d0be8565b33cee6bab0b`。48 组独立状态和权重做 12 次换输入 Replay，Q/K/V/Z 与 Conv state 全部 finite 且逐位一致，输出和状态缓冲地址稳定。十组交替 AB/BA 的 CUDA Event 中位数从 **213.167 µs** 降至 **63.760 µs**，逐对中位降幅 **70.09%**，10/10 组更快。该实验使用合成输入和 Conv 权重，真实模型数据见下表。

## 真实 27B 稳态 Decode

实测驱动 `ea694243c933f20c6b0c368f579aeed2dc2dcd0a`。两臂共享权重，分别持有独立 KV、GDN 和 Graph 池。Greedy、256 个输出、128-token Prefill chunk。两档各六组交替 AB/BA，统计第 33 到第 240 个 CPU 可见输出间的 207 步。计时排除模型加载、Prefill、Graph 捕获、预热和数值诊断。

| 输入 | 原路径 TPOT | 融合 TPOT | 配对中位降幅 | 候选胜出 |
|---|---:|---:|---:|---:|
| 128 token | 12.25394 ms | **12.08044 ms** | **1.413%** | 6/6 |
| 2048 token | 12.36928 ms | **12.19156 ms** | **1.448%** | 6/6 |

两档共 510 步全量 BF16 logits finite 且逐位一致，所有正式请求的 256 个生成 token 均匹配既有同权重基线。每次计时请求 255 Replay、1 Reuse、0 Capture，Eager 计数来自 Prefill。INT4 Reference 为零，单位请求结束后 KV、GDN 与活跃 Graph 的回收检查通过。峰值 CUDA 分配 19.78 GiB，包含两臂独立的缓存和 Graph。

| 输入 | 本轮 Mini | 已归档同权重 vLLM 0.34.0 | 已归档同权重 SGLang 0.5.23 |
|---|---:|---:|---:|
| 128 token | 12.080 ms | 12.852 ms | 11.147 ms |
| 2048 token | 12.192 ms | 12.909 ms | 11.217 ms |

外部引擎数据沿用同卡、同 checkpoint、同输入与相同 Decode 窗口的独立历史实测。短档输出完全一致，SGLang 长档有输出分叉。[三引擎原始数据](../20261129_decode_paged_k8_integrated/SUMMARY.md)

## GPU 节点证据

独立运行采集短档两臂各 32 次实际稳态 Graph Replay，核对两份 SQLite SHA256 并从真实 GPU 节点复算。

| 实测 / Decode | 原路径 | 融合 |
|---|---:|---:|
| GDN 转换节点 | 48 | 0 |
| GDN Conv 节点 | 48 | 48 |
| GDN 展开拷贝节点 | 96 | 0 |
| GDN 相关准备阶段累计时间 | 0.22467 ms | 0.09104 ms |
| 全 Graph GPU 节点数 | 1753 | 1609 |
| 全 Graph GPU 首尾跨度中位数 | 12.05794 ms | 11.90052 ms |

实测减少 144 个节点，相关阶段累计节省 0.13363 ms/步。正式 TPOT 来自无 profiler 配对。本轮时间线也确认 B/A 发往辅助 stream 的路径未改动。

首跑在整机预热暴露实验接线中 `vd` 漏赋值，清理错误随后出现在堆栈尾。修复把 `vd` 移回公用作用域，并保留首次异常的原始栈。第二次沿用同一份已通过微基准数据，校验探针和 kernel 源码逐字相同。两次运行各用独立目录，最终退出码为 0。

原始 Nsight 文件保存在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/gdn-conv-pack-20261129-ea69424`。本目录含原始日志、哈希、数值与配对 JSON 和复算源码。

## 常规入口验收

实测 `f0de3f1d4400fe64ee3b7801d692ed22fc61dfd5`，通过 `--fuse-gdn-conv-pack --stack-gdn-qkv-z --gdn-lane-pack` 显式启用。入口核对 48 个 GDN 层均准备了该路径。Prefill 元数据使用原逻辑，单 token Decode 且状态已初始化时才进入新融合。新 kernel 文件与实测候选逐字相同。

定向 Graph、Engine 和 Paged Attention 共 **28 项通过，0 跳过**。常规 CLI 的长档六次 20-token 请求输出一致，各执行 19 次 Replay。首个正式请求 Capture，后五次复用。独立稳态复测六次各生成 256 个与基线匹配的 token，每次 255 Replay、1 Reuse、0 Capture。CUDA 扩展和实测源码哈希均已核对。

| 输入 | 常规入口三次 TPOT（ms） | 中位 TPOT | token/s |
|---|---|---:|---:|
| 128 token | 11.98677 / 12.05338 / 12.05055 | **12.05055 ms** | 82.98 |
| 2048 token | 12.17211 / 12.17289 / 12.17523 | **12.17289 ms** | 82.15 |

增量收益以同进程的 AB/BA 配对统计为准。常规入口日志与逐步输出时间保存在 [integrated](integrated/)。

## 本轮同批次三引擎

在同一 5090 上，常规 Mini、vLLM 0.34.0、SGLang 0.5.23 顺序执行。共用经哈希验证的权重、模型配置、固定输入及 BF16 KV。单请求 Greedy、256 输出，每档 3 次正式请求，统一统计输出 #33 至 #240。关闭前缀缓存。SGLang 使用上次已验证的进程内 Marlin N96 补齐适配，实际执行的源码哈希均已核对。

| 输入 | Mini TPOT / token/s | vLLM TPOT / token/s | SGLang TPOT / token/s |
|---|---:|---:|---:|
| 128 token | **12.051 ms / 82.98** | 12.856 ms / 77.78 | 11.150 ms / 89.68 |
| 2048 token | **12.173 ms / 82.15** | 12.915 ms / 77.43 | 11.220 ms / 89.13 |

Mini 的 TPOT 比 vLLM 低 **6.27% / 5.75%**，比 SGLang 高 **8.07% / 8.50%**。短档三引擎每次请求的 256 个 token 完全一致，两档 Mini 与 vLLM 的 token 也完全一致。长档 SGLang 三次相对 Mini 分别从第 47、21、21 个输出分叉，长档 SGLang 延迟对应同输入、同权重下的实际不同续文。最初同权重 Mini 的 TPOT 为 16.3035 / 19.4876 ms。以同一输出窗口比较，本轮常规入口的历史累计降幅为 26.09% / 37.54%。

从原始输出时间戳和 Token IDs 在本机复算，与远端 `comparison.json` 逐字一致。此次三引擎复测退出 0。数据、环境与日志见 [external](external/)，入口三次独立数据见 [integrated](integrated/)。原始文件位于 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/gdn-conv-pack-external-20261129-91468df`。
