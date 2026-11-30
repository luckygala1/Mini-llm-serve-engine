# RTX 5090 · Attention 准备与物理 KV 写入融合

从 GitHub `main` 的 `941660459b8053ec5839afe021fc3fc56056ea00` 分支。源码复查确认，原准备 Kernel 已融合有序 Q/K 统计、Norm、RoPE 和 BF16 格式转换，仍由两次 `index_copy_` 写入 K/V。原 128-token 的 32 次 Graph Replay 中，这两次写入在 16 层累计为 32 个节点、62.92 µs 每步。其位置在有序 Q/K 准备与 Varlen Gather 之间。[对历史 GPU 节点复算](profile_baseline_recheck.json)

候选在原准备 Kernel 的 K/V 分支读取固定 GPU `slot_mapping`，直接写入已有 BF16 分页缓存。地址按物理 slot、head 和 channel 计算。后续读取仍走原 Block Table 与 Seq Length，短档 Varlen SDPA 和长档 Paged K8 共用同一逻辑。K/V 中间张量与两次写入 Kernel 被移除。保留 GPU slot 范围检查以及原 Q/K 归约和 BF16 舍入。

## 定向验证与微基准

实际 GPU 微测试源码 `9c7a30a195c529abf2187e6d1af5ec8d46efd88e`，RTX 5090，SM120，PyTorch 2.13.0+cu132。两个桶覆盖 128 和 2080 token，共 16 次换输入、跨页 Replay。Q、gate、K/V 缓存、Attention 及 gate 后输出均逐位一致。物理页 ID 跳转，包括 slot 159 → 416 与 1055 → 1312。

16 层准备和写入用 CUDA Event 计时，六组 AB/BA 均更快，中位数 69.74 → 20.57 µs，配对中位降幅 70.50%。另有 28 项 Engine、Graph 和 Paged Attention CUDA 回归通过，0 跳过。[微基准](micro/probe.json) · [回归日志](gpu/cuda-tests.log)

## 完整模型 A/B

实测源码 `e96c68a4698dcf94d09bd440b0c8490e0f728c60`。同模型、同一公共 Shared-W4 权重，匹配历史验收的 128/2048 输入。使用同一 Greedy 设置和固定 256 输出，每组测量取第 33 至第 240 个 CPU 可见输出之间的 207 个间隔。A/B 各自预热和 Capture，每档六组交替配对。

| 输入 | 控制 TPOT | 候选 TPOT | 配对中位降幅 | 更快 |
| --- | ---: | ---: | ---: | ---: |
| 128 token | 11.27111 ms | 11.19493 ms | 0.648% | 6/6 |
| 2048 token | 11.31156 ms | 11.21887 ms | 0.675% | 6/6 |

两档 510 个完整 BF16 Decode logits 均有限且逐位一致。24 次正式请求每次 255 Replay、1 复用、0 新 Capture，输出全数匹配；KV/GDN/活跃 Graph 已释放，INT4 Reference 为 0。双臂整机最大 PyTorch allocated 为 19.78 GiB。TTFT 的配对中位变化为 −0.11% / +0.02%，E2E 配对中位降幅为 0.56% / 0.11%。长档 E2E 仅 4/6 更快。 [完整原始数据](gpu/model.json)

## 独立 Nsight

短档 32 次真实 GPU Replay 前后对照。每步 Kernel 节点数 825 → 793，K/V 分开写入 32 → 0，原写入累计 59.12 µs 每步。有序准备 Kernel 累计 23.17 → 25.35 µs。两次 profiler 抓取的首尾跨度中位数为 11.250 → 10.978 ms，正式收益采用无 profiler 对照。原 `.nsys-rep` 与 SQLite 位于 `/workspace/token-rush-p1-paged-kv-e96c68a/gpu_run`。本机复算与远端 JSON 逐字一致。[时间线复算](gpu/trace-summary.json) · [原始捕获 SHA256](gpu/trace.sha256)

保留 `--fuse-decode-kv-write` 显式开关，要求已有 `--fused-kv-gather --ordered-attention-stats`，默认关闭。整机检测直接调用该开关对应的模型准备方法，新增命令行接线通过本机语法检查。
