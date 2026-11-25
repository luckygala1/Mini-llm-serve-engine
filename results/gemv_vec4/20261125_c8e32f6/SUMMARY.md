# 四 warp GEMV 的连续四激活读入实验

实测 c8e32f6d075feae5bcda40ca254f3efc6113f3af，NVIDIA GeForce RTX 5090，PyTorch 2.13.0+cu132，CUDA 13.2。上轮减少每行 warp 数使 gate/up、down 分别退化 46% 和 96%。本轮两边都保留 128 线程、四 warp 一行。候选让每个 lane 读取连续两个打包字节、四个 BF16，而原路径读取相隔 32 字节的两对输入。每个 lane 负责的元素改变，FP32 归约结果允许在原有容差内变化。

32 项定向 GPU 回归通过，包括显式拒绝非对齐的连续视图、17 行尾块、不同 K、非默认流和双输入 Replay。既有基线和候选来自同一个编译产物。形状使用合成输入，九份权重轮换；每张 Graph 有 36 次投影，每轮计时 8 次 Replay，十轮交替测量。数值检查在计时外，包含八个 FP64 参考行及全行与 W4 的比较。

| 形状 | 原 W4 µs | 连续读取 µs | 配对延迟降低 | 更快轮数 | 全行最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| gate_up | 40.626 | 37.316 | +8.59% | 7/10 | 3.814697e-06 |
| down | 40.903 | 36.658 | +10.19% | 10/10 | 5.722046e-06 |

百分比使用每轮配对结果。此处测量单投影 CUDA Event 时间，未采集硬件内存流量或完整模型 TPOT。完整数据及源码/扩展哈希见 benchmark.json。

复现：编译 --group128-only，运行 test_cuda_int4_gemv_group128.py，再运行 `python benchmark/benchmark_int4_gemv.py --backend vec4_ab --case all --pairs 10 --weight-copies 9 --graph-calls 36 --replays 8 --output benchmark.json`。

两种形状的配对中位数均支持继续验证，down 十轮一致，gate/up 有三轮退化。PTXAS 显示两种 W4 实现均为 40 个寄存器、1 个 barrier。下一项实验优先隔离 64 个 down 投影，在真实模型上验证 TPOT 和 logits，再决定是否扩展到 gate/up。
