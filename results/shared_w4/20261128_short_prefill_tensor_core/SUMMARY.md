# RTX 5090 · 49 / 97 Token Prefill 的 MLP 热点与 Tensor Core 对照

使用公共 27B AWQ W4、同权重同 Prompt，基线代码为 `9d120b8df97ea5b00c22c11073c63c8a89f7b674`。RTX 5090，PyTorch 2.13.0+cu132，Nsight Systems 2025.6.3。模型及配置哈希、实际输入和加载计数见 `manifest.json` 与 `result.json`。沿用 `ordered_prefill_gdn_ab` 及其 Attention Q/O 优化。

## GPU 热点

以两个输入各预热一次后，抓取两次独立 Prefill。按实际 CUDA launch correlation 和 NVTX 投影范围分类。每次 4621 个 GPU kernels，497 个投影，每个投影都关联到实际 kernel。

| Prompt | GPU kernel 时间并集 | MLP gate / up / down GPU 累计 | MLP 占 kernel 累计时间 | 其余 GDN 投影合计 |
|---|---:|---:|---:|---:|
| math49 | 463.45 ms | 281.50 ms | 60.74% | 130.88 ms |
| wiki97 | 709.87 ms | 441.90 ms | 62.25% | 199.84 ms |

两个长度的三个最大的投影均是 MLP。49 行依次为 down 113.11 ms、gate 84.23 ms、up 84.15 ms。97 行分别为 151.26、145.33、145.32 ms。GPU kernel 首尾跨度内各有 14.41 ms 与 14.10 ms 的间隙。Profiler 时间用于定位热点。

## 整机 A/B

基于已验证的 128 行实验，将单次 INT4 → BF16 物化加 BF16 Tensor Core matmul 用在本轮 49、97 行的 192 个 MLP 投影。额外的形状判断和投影包装仅在实验脚本内。两臂使用同一模型与单槽 Graph 复用，GDN、Attention、Decode 与调度一致。每个 Prompt 六对正式请求，交替两臂顺序，另有诊断和 Capture 预热。每个正式请求 0 Capture、1 Reuse、19 Replay、1 正常 Eager Prefill，资源回收通过且 INT4 Reference 调用为零。

| Prompt | TTFT 中位数，基线 → 候选 | TTFT 配对降幅 | 请求中位数，基线 → 候选 | 请求配对降幅 |
|---|---:|---:|---:|---:|
| math49 | 473.70 → 236.01 ms | 50.16%（6/6） | 780.33 → 542.56 ms | 30.47%（6/6） |
| wiki97 | 720.02 → 331.42 ms | 53.95%（6/6） | 1027.47 → 638.83 ms | 37.81%（6/6） |

两个 Prompt 的稳态 TPOT 均约为 16.1–16.2 ms，每档只赢 3/6 对。候选在正式样本中的 PyTorch 峰值分配比基线分别增加约 129.7 MiB 和 87.4 MiB。当前未采集 vLLM 或 SGLang 的同两个 Prompt，不能据此计算跨引擎收益。

两个 Prompt 的全部 20 个输出 ID 一致，全部诊断 logits 有限，仍存在数值变化。Prefill logits 相对 L2 分别为 1.52% 和 0.65%，20 步最差分别为 4.06% 和 6.03%。20 步最大绝对差分别为 1.3515625 和 0.75。这两个样本验证了性能收益，数值覆盖不足以确认质量等价，继续保留为实验候选。下一轮应对 49/97 行扩大同上下文 teacher-forced 检查，再采集候选启用后的 GPU 时间线，以确认 GDN 投影的实际剩余占比。

Nsight 原始文件留在 GPU 机的 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/prefill-short-profile`，哈希见 `trace_sha256.txt`。如需重算，将 trace.sqlite 放在本目录并运行 `python analyze.py`。配对原始记录见 `result.json`，GPU 执行日志见 `ab.log` 和 `nsys.log`。
