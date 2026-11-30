# RTX 5090 · Paged K8 归约与输出门控

基线为 `941660459b8053ec5839afe021fc3fc56056ea00`。复算既有长档 32 次 Nsight Replay，16 个 `merge_tiles` 节点累计 32.31 µs，两个后置 BF16 gate 算子每层各启动一次，共 32 个节点、26.13 µs 每步。[原时间线归因](baseline.json)

候选复用 Paged K8 的已有合并 Kernel，在写出前执行 sigmoid 和乘法。保留 Attention 到 BF16、Sigmoid 到 BF16 以及最终输出的 BF16 舍入点。短档 Varlen SDPA 继续走原 gate，由模型在 Paged K8 路由命中时启用。[PyTorch CUDA sigmoid 源码](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu)

## RTX 5090 微基准

实测 `d99cdf6114195e83b02ae38fbe59d498609ef85b`。SM120，PyTorch 2.13.0+cu132。所有 65,280 个有限 BF16 gate 输入的 sigmoid 逐位匹配，2048/2304-token 桶中 12 次换输入、换长度的完整 gated Attention Replay 全部有限且逐位一致。

| 16 层 tile merge + gate | 原中位时间 | 候选中位时间 | 配对中位降幅 | 更快 |
| --- | ---: | ---: | ---: | ---: |
| 16 tiles | 61.54 µs | 32.89 µs | 46.58% | 6/6 |
| 18 tiles | 69.71 µs | 39.01 µs | 44.05% | 6/6 |
| 32 tiles | 92.26 µs | 61.53 µs | 33.30% | 6/6 |

三个档位的控制和候选均为 40 个寄存器、0 spill、0 共享内存字节。候选直接写出门控后的 BF16 向量。[微基准原始数据](micro/probe.json)

## 27B 整机

实测 `ba6b5edfa30613e7eed9f347bd0ddfa7bd1624f2`。28 项 CUDA 回归通过、0 跳过。2048-token 固定输入，256 输出，稳态窗口为第 33–240 个 CPU 可见输出。六组 AB/BA 的 TPOT 中位数为 11.32542 → 11.25823 ms/token，配对中位降幅 0.507%，5/6 更快。TTFT 与 E2E 的配对变化均小于 0.14%，各 3/6 更快。255 步完整 Decode logits 有限且逐位一致，12 次正式请求全部匹配历史 token。每次 255 Replay、1 复用，KV/GDN/Graph 回收检查通过，INT4 Reference 为 0。双臂整体 GPU peak allocated 为 19.45 GiB。[整机原始数据](gpu/model.json)


## 独立 Nsight

分别采集同输入下 32 次实际 Graph Replay。按完整 CUDA 符号在 merge 之后识别 sigmoid 与 BF16 multiply。每步 gate 节点 32 → 0，GPU Kernel 节点 857 → 825。控制臂 merge 累计 37.54 µs，独立 gate 累计 29.70 µs。候选归约加 gate 共 36.76 µs。GPU 首尾跨度中位数为 11.163 → 11.120 ms。正式 TPOT 来自无 profiler 配对。原始报告位于 `/workspace/token-rush-p1-paged-gate-ba6b5ed/gpu_run`，已下载并核对 SHA256。[控制臂节点](gpu/trace-control.json) · [候选节点](gpu/trace-candidate.json) · [捕获 SHA256](gpu/trace.sha256)
