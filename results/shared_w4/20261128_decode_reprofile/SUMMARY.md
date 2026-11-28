# RTX 5090 · 对称 GEMV、GDN 堆叠和 KV gather 后的 Decode 时间线

使用 `b8f7fc0afa1a72adccd07d8f292c74d75df738dd`，同一公共 27B W4 checkpoint、同一 2048 Token WikiText Prompt。从第 33 个 CPU 可见输出后采集 32 次连续 Graph Replay。模型加载、Prefill、预热和 Capture 在范围之外。请求最终 256 个输出与原 Mini 完全一致，0 次重建 Capture、1 次复用、255 次 Replay、16 次正常 Eager Prefill。GPU 时间线与正式稳态计时独立。

| 指标 | 原 shared-W4 trace | 当前三项优化 trace |
|---|---:|---:|
| 每次 Replay GPU kernels | 2681 | 2345 |
| GPU 首尾跨度中位 | 19.353 ms | 17.890 ms |
| GPU 忙时间并集中位 | 18.737 ms | 17.328 ms |
| GPU 内部间隙中位 | 0.615 ms | 0.562 ms |
| INT4 GEMV，计数 / 平均 GPU 累计 | 432 / 11.339 ms | 384 / 10.756 ms |
| MLP 合并 gate/up，64 次 | 5.001 ms | 4.797 ms |
| MLP down，64 次 | 2.541 ms | 2.452 ms |
| SDPA，16 次 | 2.657 ms | 2.643 ms |
| GDN a/b Warp Reduce，计数 / 平均 GPU 累计 | 96 / 0.431 ms | 48 / 0.218 ms |
| 新直接 KV gather | — | 16 / 0.350 ms |
| BF16 LM Head，1 次 cuBLAS GEMV | 1.625 ms | 1.626 ms |

旧 trace 来自 `20261128_raw_decode_baseline`，两次均有 32 个稳定 Graph launch 签名。前后 trace 比较用于定位成本，整机收益采用独立的配对结果。当前 MLP 两个投影组共 7.249 ms，约占 GPU kernel 首尾跨度的 40.5%。这支持先验证两输出行共用一次激活加载的 CTA 映射。CUDA launch 与 GPU kernel 的时间分开。各组按实际符号和网格统计，原始 trace 保留在开发机 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-reprofile`，报告和 SQLite 哈希在 `trace_sha256.txt`。

## 两输出行 CTA 的微基准

候选保留上一轮对称 scale/min 语义。每个 128-thread CTA 对两行保留独立的 FP32 累加器和原归约顺序，并复用该组内的四元素 BF16 激活加载。两种矩阵各轮换九份实际层权重，真实 RTX 5090 在 12 对 AB/BA CUDA Event 中测 Graph Replay。基线与候选均有限且 FP32 逐位一致，换输入 Replay 通过。两臂均 40 个寄存器、1 barrier、零 spill。微基准未采集访存计数器，缩短时间的硬件原因仍属假设。

| 形状 | 原对称 Vec4 | 双行 CTA | 配对降幅 |
|---|---:|---:|---:|
| 合并 gate/up，34816 × 5120 | 70.15 µs | 58.85 µs | 16.11%（12/12） |
| down，5120 × 17408 | 35.35 µs | 36.37 µs | −2.89%（0/12） |

整机只替换 gate/up。down 的负结果保留。算子实验从 `b8f7fc0` 的 `int4_gemv_group128.cu` 应用 `rowpair.patch`，将输出副本命名为 `rowpair.cu`，与 `probe.py` 一起使用 `TORCH_CUDA_ARCH_LIST=12.0` 及独立扩展缓存目录构建。整机 `model_ab.py` 校验该扩展的 SHA，并导入上一轮的 `raw_decode.py` 和 Shared-W4 loader；其中 Python 调用次数只覆盖首次 Capture，正式 Replay 次数单独验证。

## 只替换 gate/up 的 27B A/B

两臂共享同一模型，独立 KV/GDN/Graph 池。对称 GEMV、GDN a/b 堆叠和融合 KV gather 均启用。候选仅切换 64 组合并 gate/up，down 保留原路径。128 和 2048 输入各四组 AB/BA，256 输出，其中第 33 到 240 个输出之间的 207 步计入 TPOT。诊断两档共 78 份 Decode logits 有限且逐位相同，16 次正式请求全部 256 个 ID 与原 Mini 一致。每次正式请求 0 Capture、1 Reuse、255 Replay，零 INT4 Reference，资源检查通过。

| 输入 | 原 TPOT | 双行 gate/up TPOT | 配对降幅 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|
| 128 Token | 15.5033 ms | 14.8007 ms | 4.12%（4/4） | 67.56 / 78.00 / 89.75 tok/s |
| 2048 Token | 18.0833 ms | 17.4516 ms | 3.52%（4/4） | 57.30 / 77.56 / 89.22 tok/s |

四对降幅范围分别为 3.96%–5.06% 和 3.41%–3.58%。相同权重和测量边界下，Mini TPOT 仍约是 vLLM 的 1.15 倍与 1.35 倍。在 2048 Token 档，SGLang 的续文与 Mini 有分叉。vLLM、SGLang 来自此前各自独立运行；本轮收益只用 Mini 的配对样本计算。

## 正式入口

通过 `--rowpair-gate-up` 启用，仅用于同时开启 `--symmetric-vec4` 的 64 个堆叠 gate/up。使用 `TORCH_CUDA_ARCH_LIST=12.0 python setup_int4.py --group128-only build_ext --inplace` 构建。正式 CUDA 回归 34 项通过、0 项跳过，覆盖奇数输出行拒绝、原对称 Vec4 路由以及一般 group128。另有 20 项 CPU 回归通过，2 项 CUDA 专项跳过。正式 CLI 同时启用四项优化和 Graph 复用，五次预热后请求均保留既有 20 个输出，每次 0 Capture、1 Reuse、19 Replay。短 CLI 用来核对路由，TPOT 引用独立的 207 步配对。
