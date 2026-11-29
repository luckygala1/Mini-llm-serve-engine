# RTX 5090 · GDN 双 stream 常规入口验收

实测提交 `e7188947742df907441cb181a722ca92316199c3`，RTX 5090，驱动 610.57.04，PyTorch 2.13.0+cu132，Nsight Systems 2025.6.3。使用原有公共 27B Shared-W4 AWQ 权重并加载 496 个 INT4 Linear。与 K8 基线核对了权重、配置和语料 SHA256，以及 6 份实测源码和 7 个 CUDA 扩展的哈希。

常规入口通过 `--gdn-ab-stream --fuse-gdn-ab-gates` 启用。Decode Graph Session 持有辅助 stream。GDN 的 B/A 投影和门控与 QKV/Z 投影并行提交，在 recurrence 前汇合。使用同一权重、张量和运算。该入口默认关闭。[串行与双 stream 的 12 组配对证据](../20261129_decode_gdn_ab_stream/SUMMARY.md)

## 正确性

定向测试 28 项通过，0 跳过。CLI 长档正式执行 6 次，各生成 20 token、Replay 19 次，输出都与既有基线一致。正式序列的首个请求创建 Graph，后 5 次复用。另有独立诊断和 Graph seed。

稳态跑分的 6 个请求各生成 256 token，输出完整匹配基线。每次执行 255 次 Replay，复用 Graph 1 次。Eager 计数来自 Prefill，短档 1 次、长档 16 次。INT4 Reference 为零。KV、GDN 和活跃 Graph 的回收检查通过。前一轮配对已验证 510 步 logits finite 且逐位一致，本轮复核的是常规入口、生成序列和实际 GPU dispatch。

## 稳态 Decode TPOT

单请求、Greedy、BF16 KV。每档 3 次正式请求，计算第 33 到第 240 个 CPU 可见输出之间的 207 个间隔。模型加载、Prefill、Graph Capture、预热和 profiler 均在正式窗口外。

| 档位 | Mini 三次实测（ms/token） | Mini 中位数 | 已归档 vLLM 0.34.0 | 已归档 SGLang 0.5.23 |
|---|---|---:|---:|---:|
| 128 输入 | 12.2531 / 12.2461 / 12.2328 | **12.2461 ms / 81.66 tok/s** | 12.852 ms | 11.147 ms |
| 2048 输入 | 12.3662 / 12.3781 / 12.3680 | **12.3680 ms / 80.85 tok/s** | 12.909 ms | 11.217 ms |

vLLM 与 SGLang 为之前同卡、同权重、同输入和同输出窗口的独立实测。按历史中位数，Mini 的 TPOT 比 vLLM 低 4.71% 和 4.19%，比 SGLang 高 9.86% 和 10.26%。短档的生成 token 一致。SGLang 长档的生成 token 有分叉，性能对照保留该限制。双 stream 的因果收益采用前一轮同进程 AB/BA 配对值，短档下降 1.449%，长档下降 1.323%，两档各 6/6 组更快。[外部引擎原始记录](../20261129_decode_paged_k8_integrated/SUMMARY.md)

## GPU 时间线

独立采集短档 32 次稳态 Replay。已用原始 SQLite 复算 `streams.json`。两个 stream 上实际分别执行 B/A Warp Reduce 与融合门控、QKV/Z 及准备操作。每步观察到 B/A GEMV 48 次、门控 48 次。两类各与 QKV/Z 平均重叠 0.327110 ms、0.070149 ms，合计 0.397258 ms/步。整个 Graph 节点的 GPU 时间并集均值 11.701 ms，首尾跨度中位数 12.130 ms，内部间隙中位数 0.429 ms。正式 TPOT 取无 profiler 运行。

远端命令正常退出，SSH 转发掉线后重新连接取回同一后台任务的产物。原始 Nsight 报告和 SQLite 位于 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/gdn-ab-stream-integration-20261129-e718894/gpu_run`。仓库保留哈希、可复算 JSON、日志和验证脚本。

已有同权重 trace 在短档测得 Mini Attention 约 0.436 ms/步，SGLang 约 0.151 ms/步。短档继续验证 K8 是否保持精确输出及其真实耗时，独立评估后再决定是否试验整机路由。[短档瓶颈对照](../20261129_decode_sglang_nodes/SUMMARY.md)
