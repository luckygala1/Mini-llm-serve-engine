# RTX 5090 · 公共 27B INT4 权重单请求对照

同一份 17,646,863,912 字节的公共 AWQ W4 checkpoint，权重 SHA256、配置 SHA256、128 个固定输入 ID 与 20 个 greedy 输出 ID 见 report.json。BF16 激活。引擎顺序串行，各自预热一次并计时五次。完整请求时间统计从请求提交至最后一个 Token ID 在 CPU 可见，排除进程启动、模型加载和首次预热。该指标含 Prefill，且仅覆盖单请求及固定长度。具体配置见 run.sh。

| 引擎 | 完整请求中位 ms | 五次范围 ms | 含 Prefill 的输出 IDs/s |
|---|---:|---:|---:|
| Mini Engine，3203916 路由，ordered_prefill_gate_up64 | 1194.29 | 1189.63–1232.73 | 16.75 |
| vLLM 0.34.0，原生 Marlin 路径 | 322.27 | 321.92–322.85 | 62.06 |
| SGLang 0.5.23，原生配置 | — | — | — |

vLLM 的请求延迟约为 Mini 的 27.0%，在该工作负载下的请求速度为 **3.71×**。两套已完成的引擎各自的全部六轮均生成一致的 20 个 Token ID。Mini 成功接入 496 个 packed INT4 模块，使用 1 次 Capture、19 次 Replay。Mini 的首 Token 中位 778.48 ms，已经超过 vLLM 整个请求中位；Mini 的 Prefill 应优先做新时间线定位。vLLM 的分段诊断独立采集，正式数据采用没有诊断统计的运行。

SGLang 已读完权重文件，随后在 compressed-tensors WNA16 的 Marlin 重排阶段退出。错误为 N=96 无法按 tile N=64 整除。主进程退出码 137，子进程日志先报形状错误，未得到延迟样本。vLLM 日志明确记录其 Marlin 路径对部分层执行 padding 与截取。当前 SGLang 结果代表本版本对本权重的实际加载行为，其性能仍待验证。

独立 vLLM 诊断通过同权重、同输入和六轮输出一致性复核。其框架内部首 Token 延迟中位为 99.70 ms，engine-core 解码 TPOT 中位为 12.71 ms。Mini 的主进程 CPU 可见首 Token 与稳态 TPOT 分别为 778.48 ms 和 16.28 ms。分段时钟和边界不同，不能直接用于严格加速比。可比的完整请求结果及 Mini 首 Token 已超过 vLLM 整个请求的事实，支持先定位 Mini 在这份公共 checkpoint 上的 Prefill 热点。
