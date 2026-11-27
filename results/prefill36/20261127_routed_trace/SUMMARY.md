# Prefill-36 · 128-token 最新路由的实际 GPU 热点

测试基于 176715f，RTX 5090，Nsight Systems 2025.6.3，原 401-linear GPTQ+MSE 权重。预热一次，再采集一次 128 输入、1 输出请求。模型加载与预热均在捕获开始前完成。采集得到的输出 ID 与预热一致。

| 投影 | 调用数 | GPU 累计 ms | 占比 |
|---|---:|---:|---:|
| mlp.down_proj | 64 | 150.425 | 20.60% |
| mlp.gate_proj | 64 | 149.669 | 20.49% |
| mlp.up_proj | 64 | 149.588 | 20.48% |
| linear_attn.in_proj_qkv | 48 | 71.050 | 9.73% |
| linear_attn.in_proj_z | 48 | 58.811 | 8.05% |
| linear_attn.out_proj | 48 | 45.401 | 6.22% |
| self_attn.q_proj | 16 | 44.315 | 6.07% |
| self_attn.o_proj | 16 | 26.814 | 3.67% |
| other | 4315 | 11.376 | 1.56% |
| self_attn.v_proj | 16 | 8.176 | 1.12% |
| self_attn.k_proj | 16 | 8.160 | 1.12% |
| lm_head | 1 | 6.600 | 0.90% |

GPU 时间线包含 4716 个 kernel。401 次 GEMM 全部通过 NVTX 与实际 CUDA launch correlation 归属到唯一投影，并校验了每次的网格尺寸。首尾 kernel 间隔 749.367 ms，其中 kernel 覆盖 730.383 ms，间隙 18.984 ms。总和及占比针对该次带标记的时间线，正式端到端配对测量见 Prefill-35。

MLP 的三类投影合计 449.681 ms。Gate 和 up 具有相同形状 N=17408、K=5120，共占 40.97%。两者当前均用 BM32，而 down 已用 BM64。下一项可检验的假设是在 gate/up 的 128 行输入上使用现有 BM64，减少跨行块重复解包权重。更大的 tile 也可能损失并行度。若 gate/up 本身降低 10%，本次时间线对应约 29.93 ms GPU 时间。实际收益需由配对实验判定。

复现时用 nsys profile 的 cudaProfilerApi 捕获 collect_trace.py，导出 trace.sqlite 后运行 analyze.py。原始二进制在开发机 /tmp/prefill10job-XYUF/corrected/official/prefill36/；本目录归档完整 kernel 时间线、投影映射、统计、日志和原文件 SHA256。公共 496-linear 权重的三引擎对照单独运行。
