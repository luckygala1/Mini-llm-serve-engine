# RTX 5090 · Mini/SGLang 短档稳态 Decode 时间线

同一个公共 Shared-W4 AWQ 27B checkpoint，同一个 128-token Prompt，BF16 KV，单请求贪心输出 256 token。Mini 和 SGLang 0.5.23 的全部输出与此前无 profiler 基线完全一致。两边各捕获输出第 34 至第 65 个 token 对应的 32 次 Graph Replay。SGLang worker 确认 scheduler forward 290 至 321，batch size 为 1。GPU 为 RTX 5090，驱动 610.57.04。Mini 实验代码 `256cf78`，SGLang 复验代码 `4b6c062`。 [正式同权重计时](../20261129_decode_paged_k8_integrated/SUMMARY.md)

| 128-token 输入指标 | Mini | SGLang |
|---|---:|---:|
| 先前无 profiler 稳态 TPOT | 12.406 ms | 11.147 ms |
| CUDA Graph Replay | 32 | 32 |
| Graph 节点 / Decode | 1753 | 724 |
| Graph kernel GPU 首尾跨度，中位 | 12.218 ms | 11.062 ms |
| Graph kernel GPU 忙时间并集，平均 | 11.778 ms | 10.979 ms |
| Graph 内部 GPU 空隙，中位 | 0.441 ms | 0.083 ms |
| Graph kernel 累计，平均 | 11.778 ms | 12.308 ms |
| Graph 跨 stream kernel 时间重叠，平均 | 0 | 1.325 ms |
| Graph 外 kernel 累计，平均 | 0.0006 ms | 0.0294 ms |

SGLang 的辅助 stream 每步执行 48 次 Marlin，累计 1.325296 ms。其中 1.325276 ms 与主 stream 的 Marlin kernel 重叠。按该版本 Qwen3.5 的小批量 Graph 分流，这对应 48 层 GDN 的 B/A 投影与 QKV/Z 投影并行。记录到的同一 stream 时间戳重叠约 0.0038 ms/步，已独立扣除。两引擎每步各执行 304 个 INT4 投影节点。Mini 的投影 kernel 累计 8.626 ms，SGLang 的 Marlin 累计 9.829 ms。跨度差来自实际执行顺序、重叠、节点间隙及算子时间的共同作用。 [SGLang v0.5.23 的 Graph 分流](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/qwen3_5.py#L823-L835)

Mini 的 GDN B/A GEMV 本身为 0.216 ms/步，现有融合门控另占约 0.039 ms。下一轮值得配对验证的是在保持 QKV/Z 和 B/A 数学及权重不变的前提下，将 B/A 提交到 Graph 辅助 stream，在 GDN recurrence 前汇合。收益上限应以 Mini 自身的 B/A 与门控开销为参考，实际收益还要扣除依赖事件与并发资源竞争。两份 trace 的短档 Attention 核心累计约为 0.436 ms（Mini）与 0.151 ms（SGLang），后者含合并节点。相同输入下该段仍有可定位差距。

第一次启动在 SGLang 加载前缺少 `raw_decode` 导入路径。修复后复用 Mini 时间线。第二次 SGLang 在 Nsight 捕获中一次返回两个 token，触发正式计时的单 token 校验。第三次仅放宽了诊断流的合并限制，全序列一致，GPU 捕获边界和 32 次 Replay 校验通过。无 profiler 基准的单 token 校验保留。失败日志在本目录，失败的部分 Nsight 报告和成功的原始文件保存在远端验收目录。

两份 SQLite 已校验 SHA256。用 `verify_trace.py` 重新比对输出并复算，`comparison.json` 与远端导出逐字一致。`analyze_streams.py` 可从 SQLite 复算 `streams.json`，其中包含各 stream 原始 kernel 耗时和跨 stream 交集明细。Profiler 延迟单独保留，正式 TPOT 来自上表的无 profiler 测试。
