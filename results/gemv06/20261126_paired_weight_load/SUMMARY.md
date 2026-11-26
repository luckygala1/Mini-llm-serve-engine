# GEMV-06 · 把合并 gate/up 的两轮权重读合为一次

GEMV-03 节点时间线中，合并 gate/up 在固定上下文 Decode 每步出现 64 次，累计 5.105 ms，占 GPU 节点跨度 33.24%。GEMV-05 缩短末级归约在八对算子计时中配对降幅中位数为 0.39%。本轮检验权重读取粒度。基线为 f24c92912f98da739562fd6bf1833ddad483da29 的通用 Vec4 和融合后处理。

实验在加载时重排量化码，把同一 lane 相邻两轮各自使用的 16 位码字放在一起。候选每两轮读取一个 32 位字，依次消费低、高半字。权重值、算术顺序、scale/min、激活读取、四 Warp 行映射及后处理一致。cuobjdump 的 loads.txt 含候选的 32 位加载。ptxas 对两臂均报告每线程 40 个寄存器、1 个 barrier、零 spill。以上是静态指令和编译资源，本次没有 DRAM 计数器测量。

|RTX 5090 对照|基线中位|候选中位|配对延迟降幅中位|候选更快|
|---|---:|---:|---:|---:|
|合并 gate/up，34816 × 5120，µs/投影|73.337|71.343|3.16%|8/8|
|27B 完整引擎第一批，ms/token|14.570|14.437|1.03%|5/8|
|27B 完整引擎独立复测，ms/token|14.501|14.335|1.11%|5/8|

算子基于轮换的九套合成权重，两臂均预热，CUDA Event 测 12 次 Replay × 18 次调用。九套权重和换输入后的两张 Graph 输出都有限且逐位相等。离线权重重排在计时外。

整机每批在独立进程加载一次相同 GPTQ+MSE g128 权重，同一 16-token prompt，greedy 生成 20 token。两个臂共享常规权重，候选另有重排的 packed bytes。两臂都采用现有两项 Norm、GDN Conv 与 Gate/Up 后处理融合、graph_paged 和合并投影。在不计时的诊断请求中收集 20 步输出 logits，每批最大绝对差均为 0，全部有限。两批共 36 个请求生成的 20 个 IDs 全部相同，每请求 1 次 Capture、19 次 Replay、1 次 Prefill Eager，KV/GDN/Graph Session 释放，401 个 INT4 Linear 的 Reference 调用均为 0。

正式计时交替 AB/BA，测第 3–20 个 token 的 engine.step，两端同步，排除 Prefill、首次 Capture 与逐步诊断。合并 16 对的延迟降幅中位数为 1.06%，10/16 对更快；范围 −10.84% 至 +1.56%。两批中位数方向一致，单对波动明显。保留候选用于后续验证。当前实现为同时支持 Prefill 和 Decode，在原权重之外保留 64 份重排码，总计 5.3125 GiB（按张量大小计算，未测 allocator 峰值）。该开销限制了直接部署的价值。后续优先验证共享持久权重布局能否保留收益，并测 Prefill 成本、峰值显存和 TPOT。

**复现**　在隔离工作树应用 candidate.patch，使用 CUDA 13.2、SM120 和 PyTorch 2.13.0+cu132 通过 setup_int4.py --group128-only 构建扩展。measure.py 接受新的 JSON 输出路径。在独立空目录中使用同一工作树的 src、benchmark、仓库根目录作为 PYTHONPATH，运行 engine.py，分别产生每批 engine.json。checkpoint SHA、prompt、各次请求结果和全部配对延迟见原始 JSON。此次结果为 Mini 引擎内部 A/B。
