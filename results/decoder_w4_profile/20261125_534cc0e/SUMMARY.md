# RTX 5090 上的 decoder_w4 固定上下文节点采集

在 534cc0e32cca74f357d9f768d566115fa72f5f4b 上启用 decoder_w4 和两种归一化融合。对同一请求位置 32、有效 KV 长度 33 的状态执行 32 次 Replay。预热、Prefill、Capture 和状态恢复均在被分析的 Graph 节点区间之外。最终 token 46265 与之前同一配置的固定生成一致，释放断言通过。

32 次 Replay 的节点身份、符号和网格均一致，每次 2986 个 kernel。首个 kernel 开始到最后一个 kernel 结束的平均跨度为 17.317 ms，中位数 17.317 ms。401 个 INT4 GEMV 累计平均 13.079 ms，相当于跨度的 75.5%。这是 Nsight Systems node trace 下的 GPU 时间；生产 TPOT 见前一轮独立配对记录。

| CUDA 符号 | grid X | block X | 每次 Replay 调用 | 累计平均 ms |
|---|---:|---:|---:|---:|
| int4_gemv_group128_kernel | 17408 | 128 | 128 | 5.673 |
| int4_gemv_group128_kernel | 5120 | 128 | 128 | 3.812 |
| int4_gemv_group128_kernel | 10240 | 128 | 48 | 1.192 |
| int4_gemv_warp_reduce_kernel | 248320 | 256 | 1 | 1.068 |
| int4_gemv_group128_kernel | 6144 | 128 | 48 | 0.739 |
| int4_gemv_group128_kernel | 12288 | 128 | 16 | 0.457 |
| kernel | 12 | 32 | 96 | 0.416 |
| vectorized_elementwise_kernel | 1 | 128 | 526 | 0.406 |
| vectorized_elementwise_kernel | 17 | 128 | 256 | 0.247 |
| unrolled_elementwise_kernel | 1 | 128 | 194 | 0.224 |
| fused_recurrent_gated_delta_rule_fwd_kernel | 768 | 32 | 48 | 0.195 |
| vectorized_elementwise_kernel | 5 | 128 | 256 | 0.191 |
| elementwise_kernel | 12 | 128 | 128 | 0.184 |
| fmha_cutlassF_bf16_aligned_32x128_gmem_sm80 | 1 | 32 | 16 | 0.181 |
| _decode_rmsnorm | 1 | 256 | 129 | 0.180 |
| int4_gemv_group128_kernel | 1024 | 128 | 32 | 0.138 |
| elementwise_kernel | 128 | 128 | 64 | 0.112 |
| conv_depthwise2d_forward_kernel_generic | 20 | 1024 | 48 | 0.112 |

首选下一项实验是 MLP gate/up 的成对投影。两者共用输入，64 层共 128 次同形状 GEMV，输出宽度 17408 的组独占 5.673 ms，占跨度 32.8%。先以相同 FP32 输出、相同归约顺序做成对调度的独立对照，再决定是否接入引擎。两份量化权重仍须读取，不能将整个算子时间作为可实现收益。

grid X=5120 的组混有不同输入宽度，通用 elementwise 符号也可能来自多个 Python 算子。本次未将它们进一步分摊。硬件带宽和具体 stall 原因未测。

复现时用 Nsight Systems 的 --trace=cuda,nvtx、--cuda-graph-trace=node、--capture-range=cudaProfilerApi 和 --capture-range-end=stop 运行 benchmark/profiling/decoder_w4_fixed.py，导出 SQLite 后使用同目录 summarize_graph_nodes.py。原始二进制保存在 5090 工作树；run.log 记录绝对路径及 SHA256。node_times.json 保存全部分组的逐 Replay 时间。
