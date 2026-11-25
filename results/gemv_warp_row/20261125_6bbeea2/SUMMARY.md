# 每个 warp 独立计算一行的 INT4 GEMV 验收

实测代码 6bbeea294d87737a35480f81e3c7005208af00fd，回归测试提交 585e897。NVIDIA GeForce RTX 5090，Torch 2.13.0+cu132，CUDA 13.2。最新模型节点采集的 401 个 GEMV 累计占 GPU 时间跨度约 75.5%。本轮比较四个 warp 协作计算一行与一个 warp 计算一行。候选每块处理四行，以 warp 内 shuffle 完成归约，省去块内共享内存和 barrier；每个 warp 需要处理整行全部 g128 分组。

用同一扩展二进制运行两条路径，九份轮换权重，36 个算子/Graph，8 次 Replay/计时，十轮交替 AB/BA。新符号与既有四种配置的定向回归共 25 项通过，覆盖尾部不足四行、非默认 stream 和不同输入 Replay。两种真实形状使用合成输入，所有行与 W4 对比，并抽八行对比 CPU FP64。

| 形状 | W4 µs | 每 warp 一行 µs | 配对中位延迟增加 | 更快轮数 | 相对 W4 全行最大绝对差 |
|---|---:|---:|---:|---:|---:|
| gate_up | 36.540 | 53.188 | 46.02% | 0/10 | 3.814697e-06 |
| down | 35.097 | 68.686 | 95.60% | 0/10 | 8.583069e-06 |

两个形状全部配对退化，保留 W4 引擎路由。候选在较长 K 的 down 上退化更大；长组循环或更少的行内并行度是待验证解释。没有采集 stall 计数器，也没有据此推算完整模型 TPOT。

复现：构建 --group128-only 后运行 `python benchmark/benchmark_int4_gemv.py --backend warp_row_ab --case all --pairs 10 --weight-copies 9 --graph-calls 36 --replays 8 --output benchmark.json`。全部计时、源码与运行二进制 SHA256 见 benchmark.json。
