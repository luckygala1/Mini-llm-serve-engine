# RTX 5090 · Decode 残差与 RMSNorm 融合

以 `16f3927` 的 Attention 准备融合为基线。原始短档 32 步时间线中，每步均观察到 128 组连续的 BF16 投影输出转换、残差加法和 RMSNorm，累计 GPU 时间 0.33970 ms/步。优化适用于 64 层的两个投影输出，沿用原宽度 5120 的 Triton RMSNorm 归约。单个 kernel 保留投影的第一次 BF16 舍入和残差的第二次 BF16 舍入，同时输出残差与下一层归一化输入。模型保持同一 Shared-W4 AWQ 27B checkpoint、496 个 INT4 Linear、BF16 KV 和前序优化。

## 算子验证

实测提交 `ef27d4822f17be83ae516e4273f4a9023dd80c19`。128 组独立残差、投影和 Norm 权重，14 次换输入 Graph Replay，覆盖多幅度、精确相抵及全零。两个输出全部有限、逐位一致，输出地址不变。10 组交替 AB/BA CUDA Event 配对中，128 组算子中位累时由 **348.193 µs** 降到 **188.813 µs**，配对中位降幅 **45.78%**，10/10 组更快。

## 27B 稳态 Decode

两臂共用一份权重，各自持有 KV、GDN 与 Graph 池。单请求 Greedy，256 个输出。短、长档各六组交替 AB/BA，取 CPU 可见输出第 33 到第 240 个之间的 207 个间隔计算 TPOT。模型加载、Prefill、预热、Capture 与诊断在计时区间外。

| 输入 | 控制中位 TPOT | 候选中位 TPOT | 配对中位降幅 | 候选更快 |
|---|---:|---:|---:|---:|
| 128 token | 11.55627 ms | **11.37132 ms** | **1.583%** | 6/6 |
| 2048 token | 11.68294 ms | **11.50310 ms** | **1.559%** | 6/6 |

两档共 510 步完整 BF16 logits 均有限、逐位一致。两臂的 24 次正式请求各输出 256 个相同 token，均 255 Replay、1 次复用、0 次新 Capture。Eager 只出现在 Prefill，INT4 Reference 为零，KV、GDN 与活跃 Graph 的回收检查通过。峰值分配约 19.78 GiB，含双臂预分配缓存。

## GPU 节点归因

独立运行采集了短档两臂各 32 次 GPU Graph Replay。两份 SQLite 的 SHA256 和关键执行源文件均已核对。分析器在同 stream 用连续类型转换、BF16 残差加法及原 RMSNorm 识别控制链，以实际 `_residual_norm` kernel 识别候选。

| 每步实测 | 控制 | 候选 |
|---|---:|---:|
| 残差和 RMSNorm 节点 | 384 | 128 |
| 残差和 RMSNorm 累计时间 | 0.33889 ms | 0.20672 ms |
| 全 Graph GPU 节点 | 1257 | 1001 |
| 全 Graph GPU 首尾跨度中位数 | 11.46182 ms | 11.28146 ms |
| Graph 内部间隙中位数 | 0.33012 ms | 0.28282 ms |

每步减少 256 个节点，残差准备累计少 0.13217 ms。诊断耗时和正式配对 TPOT 分别统计。两份原始 Nsight 文件保存在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/residual-norm-20261129-ef27d48`。本目录保留哈希、日志、原始统计与 [复算脚本](analyze_trace.py)。

## 常规入口验收

实测 `4494dd81f0fd691ad9a76e22dc52529e0e4e9f17`。使用 `--fuse-decode-residual-norm` 启用 64 层的单 token Graph 路由。入口提前校验 SM120、模型宽度、BF16 Norm 参数和 128 个 INT4 输出投影的布局与设备。Prefill 保持原有入口。

Graph、Engine 和 Paged Attention 共 **28 项通过，0 跳过**。正式 kernel 的 14 次换输入复验继续逐位一致。常规长档 CLI 六次生成均匹配基线，各 19 Replay，后五次复用 Graph。独立稳态复测六次各输出 256 个匹配 token，均 255 Replay、1 次复用、0 次新 Capture。

| 输入 | 常规入口三次 TPOT（ms/token） | 中位 TPOT | token/s |
|---|---|---:|---:|
| 128 token | 11.49884 / 11.46535 / 11.51240 | **11.49884 ms** | 86.97 |
| 2048 token | 11.50899 / 11.52150 / 11.50694 | **11.50899 ms** | 86.89 |

算子和整机增量收益使用同进程 AB/BA 配对结果。跨引擎数据采用常规入口当前批次。关键源码和已有 CUDA 扩展均核对 SHA256。[原始日志与 JSON](integrated/)
