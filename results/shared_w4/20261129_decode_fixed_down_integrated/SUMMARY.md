# RTX 5090 固定成对 MLP Down 正式接入

将 `1e7102a8817cfadcc51b0117da231ecb2cd1d369` 的实验胜出 kernel 接进现有 `--paired-down`。仅当 SM120 的 5120×17408 成对打包 GEMV 通过原形状、dtype 和对齐检查时，使用固定 17 对 group round 调度。每轮读一个 32 位权重字后按原顺序累加两个组。通用成对入口仍覆盖其余合法形状。Prefill 与 Decode 共用同一原布局。 [同进程整机 A/B](../20261129_decode_mlp_schedule/SUMMARY.md)

## 构建与正确性

使用常规 `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 python setup_int4.py --group128-only build_ext --inplace --force`。PyTorch 2.13.0+cu132，NVCC 13.2.51，驱动 610.57.04。正式入口从隔离目录实际导入的新扩展 SHA256 为 `6bf480926ae491a09bba6dc57a51e4f728c047fc9e3ea486e672e3f4391cf574`。GPU 回归 **36 通过，0 跳过**，覆盖真实形状、非固定尺寸成对读取、不同 Prefill tile、Graph Replay、相邻行和 Vec4 后端。常规完整模型 CLI 识别 64 个成对 Down，6 次请求的 20 个输出均与同权重基线一致，各有 19 次 Replay，后五次复用 Graph。

## 集成后稳态 Decode

同一公共 Shared-W4 27B AWQ checkpoint，两档固定输入，单请求贪心，256 输出。每档三次正式请求，以 #33 到 #240 的 207 个 CPU 可见输出间隔计算 TPOT。六个生成序列均与上一轮同权重 Mini/vLLM 完全一致。每次 255 Replay、1 Reuse、0 Capture，Eager 来自 Prefill，KV/GDN 和活跃 Graph 正常清理，INT4 Reference 为零。

| 输入 | 三次 TPOT | TPOT 中位 | tok/s |
|---|---|---:|---:|
| 128 token | 12.3065 / 12.4069 / 12.4069 ms | **12.4069 ms** | **80.60** |
| 2048 token | 14.2065 / 14.2187 / 14.2127 ms | **14.2127 ms** | **70.36** |

本轮为集成后独立复测。同进程四组 A/B 的真实增量为短档 1.10%，长档 1.23%。上一轮 [同批次三引擎测试](../20261129_decode_same_batch/SUMMARY.md) 的 vLLM 为 77.89 / 77.45 tok/s，SGLang 为 89.75 / 89.14 tok/s。长档 SGLang 只有首次测量的输出与 Mini 完全一致。

## 实际 GPU 路由

单独的长档请求只采集第 33 个输出后连续 32 次 Replay，全序列与正式结果一致。**每次 Replay 实际执行 64 个 `int4_down_fixed_pairs`，网格 5120×1×1，线程块 128×1×1**。该 kernel 均值累计 2.116 ms/步，对应上一轮通用成对 Down 节点为 2.297 ms/步。两份时间线是独立采样，正式吞吐取无 profiler 的请求。GPU kernel 总数为 1753/步。当前 Gate/Up GEMV 累计 3.735 ms，SDPA 2.004 ms。

原始 Nsight 报告及 SQLite 留在开发机 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1`，文件哈希和节点派生数据在本目录。复测驱动沿用 [同批次原始 Decode 脚本](../20261129_decode_same_batch/raw_decode.py)。校验器会重新计算完整请求时间戳，并核对 PyTorch 输出、固定路径节点与实际运行配置。
