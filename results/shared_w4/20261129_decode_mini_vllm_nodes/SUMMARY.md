# RTX 5090 · Mini 与 vLLM 的同权重长档 Decode 节点对照

Mini 版本为 `a52dae32a741459206898ae5ba71876877e907a1`，vLLM 为 0.34.0。两次独立 Nsight Systems 运行校验同一个公共 Shared-W4 27B AWQ 权重、模型配置和固定 2048-token WikiText Prompt。单请求贪心生成 256 个 token，两份完整输出与历史同权重基线一致。第 33 个输出后捕获连续 32 次 Decode，排除加载、Prefill、Graph Capture 与预热。vLLM 使用 worker 的原生 CUDA Profiler API。正式无 profiler 延迟见 [Mini 集成复测](../20261129_decode_fixed_down_integrated/SUMMARY.md) 和 [三引擎同批次稳态测试](../20261129_decode_same_batch/SUMMARY.md)。

| GPU 时间线指标 | Mini | vLLM |
|---|---:|---:|
| Graph GPU 节点 / Decode | 1753 | 723 |
| Graph GPU kernel 首尾跨度中位数 | 14.104 ms | 11.180 ms |
| Graph 内 kernel 累计 / Decode | 13.659 ms | 10.979 ms |
| Graph 外 kernel 累计 / Decode | 0.001 ms | 1.675 ms |
| 全窗口 kernel 累计 / Decode | 13.659 ms | 12.654 ms |
| 16 层 Attention 核心 / Decode | **2.004 ms** | **0.285 ms** |

Mini 的 16 个 BF16 CUTLASS SDPA 节点每步合计 2.004 ms，另有 16 个 KV gather 节点合计 0.117 ms。vLLM 的 16 个 Flash split-K Attention 主 kernel 和 16 个 combine 节点分别合计 0.159 和 0.127 ms。vLLM 的 16 次 KV 写入合计 0.023 ms。KV 写入与 KV gather 做的是不同操作。

vLLM 的 32 个 Graph 外 cuBLAS BF16 GEMV 节点与 LM Head 的网格形状、调用频次一致，每步约 1.626 ms。Mini 打包 LM Head 位于 Graph 内，每步约 1.190 ms。纳入 Graph 外 kernel 后，全窗口 GPU kernel 累计差为 1.005 ms。kernel 累计保留重叠时间，正式 TPOT 取无 profiler 的 CPU 可见输出间隔。

当前 Mini 绝对耗时最大的算子组仍是 MLP，Gate/Up 和 Down 每步分别累计 3.735 和 2.116 ms。长档对 vLLM 最大的可定位差额是 Attention 核心的约 1.719 ms。优先验证阶段性缩小该差额。此前 [直接分页 Split-K 实验](../20261128_decode_split_paged_teacher/SUMMARY.md) 在固定上下文第 21 个输出改变 Argmax。新候选先验证逐层 Q/K/V 与有效 KV 长度，再验证固定续文 logits、独立 Prompt 自由生成以及整机无 profiler TPOT。

原始 Nsight 报告与 SQLite 保留在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1`，vLLM 数据在其 `vllm_profile` 子目录。本目录保存 vLLM 派生统计、输入与输出记录、原始文本日志和时间线哈希。Mini 节点清单位于 [固定 Down 集成报告](../20261129_decode_fixed_down_integrated/nodes.json)。可将两份 SQLite 及两份节点 JSON 作为 `compare_traces.py` 的输入复算 `comparison.json`。
