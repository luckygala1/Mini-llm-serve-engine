# 同权重 128-token Prefill 热点 · RTX 5090

使用正式基准的公共 AWQ 权重和 Mini 路由 3203916，固定 128 输入和 20 个输出。用 Nsight Systems 2025.6.3 在第二次请求捕获 Prefill 的一次 engine step。加载、预热、Decode 均在捕获范围外。六次请求全部完成，模型与配置哈希、输入和输出 ID 均与正式 Mini 基线一致。

GPU trace 共 4619 个 kernel，497 个投影（496 个量化模块加 BF16 LM Head）。NVTX 和 CUDA runtime correlation 将 497 个 kernel 分配到对应投影。GPU kernel 的时间并集为 768.830 ms，首尾跨度 796.739 ms，内部空隙为 27.909 ms。这是带采集标记的 GPU 样本。正式 Mini 首 Token 中位为 778.48 ms。

| 热点 | 实际调用 | GPU 累计 ms | 累计占比 |
|---|---:|---:|---:|
| MLP down | 64 | 150.540 | 19.58% |
| MLP up | 64 | 146.143 | 19.01% |
| MLP gate | 64 | 146.010 | 18.99% |
| GDN QKV | 48 | 71.807 | 9.34% |
| GDN z | 48 | 59.245 | 7.71% |
| GDN output | 48 | 46.425 | 6.04% |
| Attention Q | 16 | 44.536 | 5.79% |
| Attention O | 16 | 27.050 | 3.52% |
| GDN b | 48 | 24.065 | 3.13% |
| GDN a | 48 | 24.059 | 3.13% |

MLP 合计 442.693 ms，占 57.58%。三类投影调用均为 ordered GEMM，128 行时派发 BM64。现有实现从共享内存读取 BF16 数据并执行标量 FP32 FMA。下一步用公共权重比较 BF16 Tensor Core 路径，并把权重解包的代价纳入对照。GDN a/b 也是这份公共 checkpoint 的可测热点，合计 48.124 ms。未采集 NCU 指标。

完整逐 kernel 记录见 kernels.json。Nsight 二进制留在远端 /workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/prefill-profile，SHA256 见 trace_sha256.txt。
