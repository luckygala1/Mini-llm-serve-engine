# INT4 GEMV group128 RTX 5090 验收

本轮验证 `thread_fold4_final_warp_reduce` 版 group128。实际加载的扩展提供了该实现标记。首版 group128 数据保留在 [上轮归档](../20261125_083207/SUMMARY.md)。

## 代码与环境

- 实际被测 SHA 为 `8725d4b10842a879f3991de8d69ff29ad06d9773`，开发机从已核对的 `origin/main` 快进到该提交。后续 `git pull --ff-only` 超时，使用校验过的 Git bundle 再确认 HEAD 一致。
- 首次快进遇到上轮未跟踪归档。逐字节核实 14 个文件与 GitHub 一致，原始归档另存备份后完成快进。相关命令和记录见 `git.log`。
- GPU 为 NVIDIA GeForce RTX 5090，Compute Capability 12.0，驱动 610.57.04。预检时显存可用 32149 MiB / 32607 MiB，GPU 利用率 0 %。
- Python `/workspace/venvs/qwen38-quant/bin/python`（3.12.11），PyTorch 2.13.0+cu132，PyTorch CUDA 13.2，NVCC 13.2.51。
- `CUDA_VISIBLE_DEVICES` 未设置。构建按实测 GPU 架构设置 `TORCH_CUDA_ARCH_LIST=12.0`，`MAX_JOBS=4`。
- 构建范围 `--group128-only`，构建成功。定向 CUDA 测试 **5 passed、0 failed、0 skipped**。本轮生产源码无修改。

## 两种 MLP 形状的 FP32 A/B

两路共享固定 seed 合成 g128 输入与 9 份地址独立的量化权重及参数，逻辑工作集 406.40625 MiB。每轮在 CUDA Graph 上测 8 次 Replay，每图 36 次 GEMV，以 CUDA Event 的设备时间除以调用次数。两路的测量顺序逐轮交换，预热和 Capture 在计时之外。

| 形状 (N × K) | Warp reduce 中位数 µs | Group128 中位数 µs | 配对中位比值 | 配对延迟降幅 | Group128 更快 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_up (17408 × 5120) | 70.606 | 44.871 | 1.57629× | +36.56% | 5/5 |
| down (5120 × 17408) | 65.348 | 39.538 | 1.64613× | +39.25% | 5/5 |

配对比值为同轮 `warp_reduce / group128`。正的降幅表示延迟下降，负值表示延迟增加。

| 形状 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_up | 1.71836 | 1.71969 | 1.57353 | 1.57629 | 1.57436 |
| down | 1.78266 | 1.78976 | 1.64613 | 1.64147 | 1.60295 |

- `gate_up` 的 5 轮均加快，单次会话内方向一致。
- `down` 的 5 轮均加快，单次会话内方向一致。

`gate_up` 表示一次 gate 或 up 投影。本次测量范围为合成输入下的 GEMV Graph Replay，尚无整模型 TPOT 和 DRAM 硬件带宽数据。

## 数值检查

两种形状的两个后端均产生形状正确的有限 FP32 输出，未发现 NaN/Inf。候选与基线全行对照、各后端抽取 8 行对 CPU FP64 的检查均通过原定 `rtol=2e-4, atol=2e-4`。

| 形状 | 对照 | 最大绝对误差 | 相对 L2 |
| --- | --- | ---: | ---: |
| gate_up | group128 vs warp_reduce，全部输出行 | 3.81470e-06 | 1.10648e-07 |
| gate_up | warp_reduce vs CPU FP64，8 行 | 1.07850e-06 | 7.33428e-08 |
| gate_up | group128 vs CPU FP64，8 行 | 1.20628e-06 | 6.88820e-08 |
| down | group128 vs warp_reduce，全部输出行 | 5.72205e-06 | 1.29513e-07 |
| down | warp_reduce vs CPU FP64，8 行 | 2.00327e-06 | 1.08469e-07 |
| down | group128 vs CPU FP64，8 行 | 1.43179e-06 | 7.92686e-08 |

原始逐轮记录、输入参数、源码 SHA256、实际加载扩展的路径及二进制 SHA256 见 `benchmark_fp32.json`。构建和定向测试原始日志见 `build.log`、`tests.log`。
