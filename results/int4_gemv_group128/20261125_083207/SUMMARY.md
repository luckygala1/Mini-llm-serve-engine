# INT4 GEMV group128 RTX 5090 验收

本轮完成 group128 构建、5 项 CUDA 定向测试和两种 MLP 形状的 FP32 A/B。

## 代码与环境

- 实际被测 SHA 为 `b8b7b0d727343a257389bb352017f1fb2fbe17fe`，代码同步方式为 `git pull --ff-only origin main`。
- GPU 为 NVIDIA GeForce RTX 5090，Compute Capability 12.0，驱动 610.57.04。预检时显存可用 32149 MiB / 32607 MiB，GPU 利用率 0 %。
- Python `/workspace/venvs/qwen38-quant/bin/python`（3.12.11），PyTorch 2.13.0+cu132，PyTorch CUDA 13.2，NVCC 13.2.51。
- `CUDA_VISIBLE_DEVICES` 为 未设置。构建按实测 GPU 架构设置 `TORCH_CUDA_ARCH_LIST=12.0`，`MAX_JOBS=4`。
- 构建范围 `--group128-only`，构建成功。定向 CUDA 测试 **5 passed、0 failed、0 skipped**。本轮生产源码无修改。

## 两种 MLP 形状的 FP32 A/B

两路共享固定 seed 合成 g128 输入与 9 份地址独立的量化权重及参数，逻辑工作集 406.40625 MiB。每轮在 CUDA Graph 上测 8 次 Replay，每图 36 次 GEMV，以 CUDA Event 的设备时间除以调用次数。两路的测量顺序逐轮交换，预热和 Capture 在计时之外。

| 形状 (N × K) | Warp reduce 中位数 µs | Group128 中位数 µs | 配对中位比值 | 配对延迟降幅 | Group128 更快 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_up (17408 × 5120) | 69.739 | 68.057 | 1.02471× | +2.41% | 5/5 |
| down (5120 × 17408) | 65.063 | 67.929 | 0.95781× | -4.40% | 0/5 |

配对比值为同轮 `warp_reduce / group128`。正的降幅表示延迟下降，负值表示延迟增加。

| 形状 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_up | 1.02471 | 1.02472 | 1.02461 | 1.02471 | 1.02460 |
| down | 0.95803 | 0.95831 | 0.95781 | 0.95781 | 0.95742 |

- `gate_up` 的 5 轮均加快，单次会话内方向一致。
- `down` 的 5 轮均变慢，单次会话内方向一致。

`gate_up` 表示一次 gate 或 up 投影。本次测量范围为合成输入下的 GEMV Graph Replay，尚无整模型 TPOT 和 DRAM 硬件带宽数据。

## 数值检查

两种形状的两个后端均产生形状正确的有限 FP32 输出，未发现 NaN/Inf。候选与基线全行对照、各后端抽取 8 行对 CPU FP64 的检查均通过原定 `rtol=2e-4, atol=2e-4`。

| 形状 | 对照 | 最大绝对误差 | 相对 L2 |
| --- | --- | ---: | ---: |
| gate_up | group128 vs warp_reduce，全部输出行 | 2.86102e-06 | 1.15853e-07 |
| gate_up | warp_reduce vs CPU FP64，8 行 | 1.07850e-06 | 7.33428e-08 |
| gate_up | group128 vs CPU FP64，8 行 | 9.17040e-07 | 7.01129e-08 |
| down | group128 vs warp_reduce，全部输出行 | 5.72205e-06 | 1.41140e-07 |
| down | warp_reduce vs CPU FP64，8 行 | 2.00327e-06 | 1.08469e-07 |
| down | group128 vs CPU FP64，8 行 | 1.44122e-06 | 9.51750e-08 |

原始逐轮记录、输入参数、源码 SHA256、实际加载扩展的路径及二进制 SHA256 见 `benchmark_fp32.json`。构建和定向测试原始日志见 `build.log`、`tests.log`。
