# RTX 5090 · 短档分页 K8 Attention 候选

历史同权重短档 trace 中，Mini Attention 约 0.436 ms/步，SGLang 约 0.151 ms/步。本实验复用已构建 K8 内核，测量其在短档能否省去现有变长 SDPA 前的 KV gather。实测探针来自 `bd434897f3778c6457b0dd72886afd048d4c5ec3`，RTX 5090，驱动 610.57.04，PyTorch 2.13.0+cu132。K8 扩展 SHA256 与长档正式验收一致。[瓶颈原始 trace 对照](../20261129_decode_sglang_nodes/SUMMARY.md)

16 组 BF16 Q/K/V，24 个 Q head、4 个 KV head、head dim 256、page 16。对两个固定 Graph 分别变更 Q、非连续物理页表和有效长度，包含页边界、128-token tile 边界和最后一页。160 档 192 次和 384 档 384 次输出全部有限、逐位相等，最大绝对误差为 0。两边输出缓冲地址保持不变。

| 固定容量 | 有效长度 | 变长 SDPA（µs/层） | 分页 K8（µs/层） | 逐对中位降幅 |
|---:|---:|---:|---:|---:|
| 160 | 129 | 19.227 | 18.572 | 3.41% |
| 160 | 146 | 19.097 | 18.572 | 2.75% |
| 160 | 160 | 19.094 | 18.571 | 2.74% |
| 384 | 161 | 28.113 | 18.710 | 33.46% |
| 384 | 192 | 28.306 | 18.710 | 33.90% |
| 384 | 256 | 28.112 | 18.719 | 33.41% |
| 384 | 383 | 31.241 | 18.718 | 40.09% |

每行 10 组 AB/BA，K8 均 10/10 更快。CUDA Event 的 GPU 时间包含 Graph 内 Attention 和相关准备算子。按 16 层简单估算，384 档可减少约 0.15–0.20 ms 的算子累计时间，真实整机 TPOT 仍需配对测量。留出 160 档的原路由，此轮整机候选只覆盖短 Prefill 后生成 256 个 token 的 384 档。

首次远端 Git fetch 因 VS Code 的 Git 凭据转发失效退出。随后通过已认证的 VS Code 终端传入原提交的 `probe.py` 并校验 SHA256，GPU 探针只运行一次。`first-attempt.log` 保留原错误。

## 真实 27B · K8 在 384 档未通过性能门

实测驱动 `0d1ca9ee0f299555d627a9be7f6adf9992302305`，模型执行源码 `e7188947742df907441cb181a722ca92316199c3`。沿用 GDN 双 stream 和 496 个 INT4 Linear，两臂共用一份模型及相同公共 Shared-W4 权重、128-token 输入、128-token Prefill chunk、256 个 Greedy 输出，并各自持有独立的 KV、GDN、Graph 池。候选仅在 384-token Decode bucket 使用分页 K8，捕获时确认 16 层进入候选路径。实验执行器对其余档位保持原路由。

255 步完整 BF16 logits 均 finite、逐位一致，max absolute error 与 relative L2 均为 0。两臂每个正式请求的全部 256 个 token 匹配。每个请求 255 次 Replay、1 次 Reuse、0 次 Capture，1 次 Eager 来自 Prefill。INT4 Reference 为 0，KV、GDN 和活跃 Graph 回收校验通过。实测峰值 CUDA 分配 19.21 GiB，包含两套独立的缓存和 Graph 池。

| 组 | 变长 SDPA TPOT（ms） | 分页 K8 TPOT（ms） | 分页 K8 延迟变化 |
|---:|---:|---:|---:|
| 1 | 12.23758 | 12.30017 | +0.511% |
| 2 | 12.25035 | 12.26787 | +0.143% |
| 3 | 12.21020 | 12.31419 | +0.852% |
| 4 | 12.24785 | 12.31662 | +0.561% |
| 5 | 12.25483 | 12.31558 | +0.496% |
| 6 | 12.25863 | 12.32047 | +0.504% |
| 中位数 | **12.24910** | **12.31488** | **+0.508%** |

六组依次交替 AB/BA。TPOT 由输出 #33 至 #240 的 207 个 CPU 可见输出间隔计算。配对变化逐对计算后取中位数。正式数据不含逐步 logits 校验和 profiler。GPU 进程退出 0。根据这轮整机结果，短档继续使用变长 SDPA。微基准收益未传递到整机，具体开销需依据两臂真实节点时间线归因。

## 真实 27B · GPU 节点归因

另起一次 Nsight Systems 2025.6.3 诊断，驱动提交 `c01c9b8cbef487664499affc9cbe9ddbdce586f3`。同一进程和模型分别捕获两臂输出 #34–#65 的 32 次稳态 Replay。每步 16 层 Attention 的 kernel 由 GPU 节点确认。两臂完整输出一致，255 步 logits 仍逐位一致。两份 SQLite 已核对 SHA256，`compare_profile.py` 可独立重算。

| GPU 测量 / Decode | 变长 SDPA | 分页 K8 |
|---|---:|---:|
| Attention 累计 | 0.47456 ms | 0.56045 ms |
| Attention 节点数 | 32 | 64 |
| 全 Graph 节点数 | 1753 | 1785 |
| GPU 首尾跨度中位数 | 12.13646 ms | 12.21390 ms |
| GPU 忙时间并集均值 | 11.70690 ms | 11.75539 ms |
| Graph 内部空隙中位数 | 0.42864 ms | 0.44709 ms |

原路径由 16 个 SDPA 节点（0.44399 ms）及 16 个 gather 节点（0.03056 ms）组成。候选路径的 QK（0.39004 ms）和 PV（0.14251 ms）合计 0.53254 ms，加上概率准备（0.01639 ms）及合并（0.01152 ms）共 0.56045 ms。两臂 Attention GPU 开销差为 0.08589 ms/步，节点首尾跨度差为 0.07745 ms，方向与正式配对一致。微基准反复访问固定的 KV bank，完整执行同时访问模型权重与中间张量。缓存或资源竞争是待测假设，本轮未采集硬件计数器。Nsight 的阶段采集用法见 [NVIDIA 文档](https://docs.nvidia.com/nsight-systems/UserGuide/)。

短档继续使用变长 SDPA。真实时间线中，基线的 MLP Gate/Up 仍为 3.693 ms/步，MLP Down 为 2.048 ms/步，GDN QKV/Z 为 1.452 ms/步。后续单算子收益需在相同的整机窗口再次验证。

两份原始 `.nsys-rep`、SQLite 和完整日志保存在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/short-k8-profile-20261129-c01c9b8`，仓库保留哈希、原始 JSON 和复算脚本。
