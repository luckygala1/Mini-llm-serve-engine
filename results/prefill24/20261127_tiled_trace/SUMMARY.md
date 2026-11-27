# Prefill-24 · RTX 5090 上 BM32 路由的完整 Prefill 热点

项目原有 GPTQ+MSE g128 权重，401 个 INT4 Linear，模型执行路径取自提交 8fb36ec 的 Prefill-21 包。固定 128 个输入 ID，输出 1 个 ID。模型加载及一次预热请求在采集范围外。两次请求均输出 283，结束时请求持有的 KV 和 GDN 资源已释放。Nsight Systems 捕获一次完整的预热后 Prefill。外部权重及依赖在后台下载。

| 角色 | 实际 GEMM 次数 | Prefill-17 BM16 累计 GPU ms | 当前累计 GPU ms | 当前 kernel 时间占比 |
|---|---:|---:|---:|---:|
| MLP down | 64 | 241.134 | 170.506 | 21.59% |
| MLP gate | 64 | 194.682 | 149.806 | 18.97% |
| MLP up | 64 | 194.581 | 149.581 | 18.94% |
| GDN QKV | 48 | 91.534 | 91.460 | 11.58% |

共采集 4,716 次 GPU kernel，其中 401 次 GEMM 均通过 CUDA 调用关联 ID 与对应模块的 NVTX 范围匹配。192 个 MLP GEMM 的行方向网格为 4，之前为 8。其余同名模块的输入和输出尺寸、输入 ID、输出 ID、checkpoint index 哈希均通过跨时间线校验。GPU kernel 时间并集为 789.783 ms，首末 kernel 跨度 809.694 ms，其中间隙为 19.911 ms。两条时间线各一个样本。正式未插桩的端到端配对结果见 Prefill-21。

MLP 仍占累计 kernel 时间的 59.50%。下一步优先在真实 MLP down 权重和输入上对照 BM32 与 BM64，保持 BN、BK、累加顺序及输出类型相同。128 行时，假设更大的 BM 能减少重复加载和解包同一权重的次数。额外寄存器和共享内存成本可能抵消收益。当前 trace 没有测到 DRAM 流量或 occupancy。假如该角色本身耗时降低 10%，按这一个样本折算约节省 17.05 ms GPU 时间。正式 TTFT 改善需要完整请求实测。

复现沿用 Prefill-17 的 nsys 命令与 Prefill-21 的 src 和已编译扩展。先运行 collect_trace.py，导出 trace.sqlite，再运行 analyze.py。compare_tiled_trace.py 校验两份 manifest 与实际 launch grid，role_comparison.json 保留全部角色。开发机原始二进制位于 /tmp/prefill10job-XYUF/corrected/official/prefill24b，校验值见 trace_sha256.txt。首次准备采集时生成脚本的字符串换行导致 SyntaxError，发生在加载模型前；修正脚本后完成本次采集。
