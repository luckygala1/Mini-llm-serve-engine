# RTX 5090 · GDN B/A 投影双 stream Decode

实测代码 `759f770412e881f3fe5e6e098fa6de1b801373a7`，RTX 5090 SM120，驱动 610.57.04，PyTorch 2.13.0+cu132。沿用 K8 验收的 27B Shared-W4 AWQ checkpoint、模型配置、权重布局、BF16 KV 和原 CUDA 扩展。当前候选由实验驱动启用。对照臂与候选臂共用一份模型，各有独立 KV、GDN 和 Graph 池。

Mini 先前的 B/A Warp Reduce 与融合门控分别为 0.216 和约 0.039 ms/步。候选 aux stream 从已生产输入的主 stream 分叉，提交同样的 B/A GEMV 和门控。主 stream 同时完成 QKV/Z、卷积和布局操作，两支在 recurrence 前汇合。候选与对照使用相同张量和运算，保持短档、长档原 Attention 路径。 [同权重 Mini/SGLang 采样](../20261129_decode_sglang_nodes/SUMMARY.md)

## 正式无 profiler 配对

各输入档六组 AB/BA，单请求、Greedy、256 输出。TPOT 取 CPU 可见输出 #33 到 #240 的 207 步。模型载入、Prefill、初次 Capture、预热和逐步 logits 检查均在计时窗口外。表中降幅为逐对百分比的中位数。

| 输入 | 串行 TPOT | 双 stream TPOT | 配对中位降幅 | 候选更快 |
|---|---:|---:|---:|---:|
| 128 token | 12.417 ms | **12.234 ms** | **1.449%** | 6/6 |
| 2048 token | 12.521 ms | **12.356 ms** | **1.323%** | 6/6 |

两档 510 步 BF16 logits 均 finite 且逐位一致，全部 24 次正式请求各自的 256 个输出都与既有同权重基线一致。每个正式请求 255 Replay、1 Reuse、0 Capture，Eager 计数仅来自 Prefill，INT4 Reference 为零，KV/GDN/活跃 Graph 校验通过。每档候选 seed 确认辅助 stream 派发 96 次预热、48 次 Capture 内调用。

| 输入 | 本轮 Mini 双 stream | 已归档 vLLM 0.34.0 | 已归档 SGLang 0.5.23 |
|---|---:|---:|---:|
| 128 token | 12.234 ms/token | 12.852 | 11.147 |
| 2048 token | 12.356 ms/token | 12.909 | 11.217 |

外部引擎为之前同卡、同权重和相同输出窗口的独立实测，短档输出完全一致。SGLang 长档曾出现输出分叉。此处两臂实际因果收益以上表六组配对为准。 [外部引擎原始对照](../20261129_decode_paged_k8_integrated/SUMMARY.md)

## 节点采样和复核

正式配对结束后独立加载一次模型，在 128-token 档捕获输出 #34–#65 的 32 次 Replay。每步实际记录 48 次 B/A Warp Reduce 和 48 次融合门控位于一个 stream，另一个 stream 上是 48 次 QKV/Z 与其准备操作。B/A GEMV 与 QKV/Z 平均重叠 0.338638 ms/步，门控与 QKV/Z 另重叠 0.070204 ms/步，总计 **0.408842 ms/步**。原始 CUDA 事件的重叠时间不直接换算成端到端收益，正式 TPOT 见配对数据。

首个实验在真实载入权重前因复用驱动漏了共享 loader 导入而退出，保留 `first-attempt.log`。修复后的正式配对和 32 步捕获都完成。远端汇总程序随后因按累计耗时排序的 stream 序号与预期相反而退出 1。根据采样中实际执行的 kernel 识别两支，重算原 SQLite 验证通过。原远端日志未改写，这次分析修复不需要重新加载模型。 `verify_model.py` 可从原始时间戳复算配对数据并检查 Graph、输出和 stream 重叠。

原始 Nsight 报告与 SQLite 保留在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/gdn-ab-stream-20261129-759f770/gpu_run`。`trace.sha256` 为经既有隧道下载的原始文件哈希。可复算文本、JSON 和失败日志已归档。
