# RTX 5090 · Gate/Up CTA 布局和读取策略

## 现有基线能说明什么

同一张卡的 K8 长档实测记录了 32 次稳态 Replay。使用 CUDA 网格、算子符号和每步调用次数定位以下三类 GEMV。逻辑字节包含各层的 UINT4 权重及 BF16 Scale。按照已归档的连续读取微基准，最佳样本为 1697.25 GB/s。最后一列是用该速率估算同样字节量的读取时间，再与实际 kernel 累计时间相减。

| GEMV | GPU 累计每步 | 逻辑读取量每步 | 逻辑读取速率 | 与连续读取对照的差值 |
|---|---:|---:|---:|---:|
| MLP Gate/Up | 3.686 ms | 5.883 GB | 1595.93 GB/s | 0.220 ms |
| MLP Down | 2.051 ms | 2.941 GB | 1434.01 GB/s | 0.318 ms |
| GDN QKV/Z | 1.439 ms | 2.076 GB | 1443.07 GB/s | 0.215 ms |

这个估算只提供候选排序的参考。连续读取运行和完整模型样本独立，未采集 DRAM 计数，布局、缓存与资源占用也可能影响差值。Gate/Up 是最大的单组 kernel，Down 的对照差值更大。现有同批次正式计时中，Mini 比 SGLang 慢 1.259 ms（128 输入，输出一致）和 1.302 ms（2048 输入，SGLang 三次续文分叉）。若长档差距完全由 Gate/Up 改善弥补，且 GPU kernel 时间节省都转化成 TPOT 降幅，需要减少该组约 35.32% 的时间。调度实验仍值得测量，后续排序要结合 Down、GDN 投影和 SGLang 的分组时间线。

复算使用 `python3 analyze_baseline.py`，结果见 [baseline_analysis.json](baseline_analysis.json)。来源为 [K8 同批次原始结果](../20261129_decode_paged_k8_integrated/SUMMARY.md) 和 [连续读取对照](../20261128_decode_gateup_read/SUMMARY.md)。

## 候选和验收

基线使用 K8 完整栈及其已加载的生产 GEMV。五个候选共享原有相邻行 packed 权重。它们在同一 FP32 累加和归约下改变每 CTA 行数，或对 packed weight load 使用 `ld.global.cg`。固定 K 的双行实现用于区分编译特化与行数变化。候选对两组输入、九层真实权重逐位比较，并更换静态输入后验证 CUDA Graph Replay。CUDA Event 记录配对样本，保留错误和负结果。

`run_probe.sh` 接收 K8 集成工作目录和已校验的公共模型目录。`run_model.sh` 再接收上述两个目录和中间的 probe 输出目录。只有数值一致、配对中位微基准降幅至少 2%、且至少六分之五配对更快的候选才加载 27B。整机共用一份权重，两臂独立 KV/GDN/Graph 池，先验证逐步 logits，再测两个输入档各四组 256-token AB/BA。两臂稳态 TPOT 取 CPU 可见输出 #33 到 #240。构建或测试完成前，运行状态以远端实际日志为准。
