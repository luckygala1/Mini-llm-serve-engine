# Prefill-10 · 保序 BN32 的 MLP down 增量

使用 GEMV-08 的 128-token Nsight Systems 数据。401 个 BN32 位于同一 CUDA Stream；将输出网格与前两个 BN32 调用的网格及实际模型调用顺序对应。5120 输出宽度的 128 次调用得到以下分解。attribute.py 校验存档 SQLite 的 SHA 并重算逐次耗时。

|投影|前两个 BN32 gridX|次数|累计 GPU 时间|
|---|---|---:|---:|
|MLP down|544、544（gate/up）|64|299.012 ms|
|GDN out|320、192（qkv/z）|48|80.394 ms|
|Attention o|32、32（k/v）|16|27.046 ms|

对耗时最多的 MLP down（N=5120、K=17408）复用 Prefill-09 的保序 BN32。两臂都用保序 gate/up，唯一区别是 Prefill 的 64 个 down 投影。Decode 使用相同 Vec4 路径。基线工作树 f24c92912f98da739562fd6bf1833ddad483da29，额外扩展取自 Prefill-09，RTX 5090、SM120、PyTorch 2.13.0+cu132。

|指标|仅 gate/up 优化，中位|额外优化 down，中位|配对延迟降幅中位|候选更快|
|---|---:|---:|---:|---:|
|128-token 单投影 CUDA Event|4.694 ms|3.783 ms|19.39%|8/8|
|真实 27B 首 token|1116.919 ms|1063.172 ms|4.76%|6/6|
|生成 20 token 的完整请求|1505.294 ms|1468.227 ms|2.32%|5/6|

算子检查覆盖四个不同层的真实权重和 Prefill 激活。四份 BF16 输出以及两次整机诊断的 20 步 logits 均有限、逐位相等。14 次请求全部生成相同的 20 个 token，每请求 1 Capture、19 Replay、1 次 Prefill Eager、零 Reference Linear；KV/GDN/Graph Session 正常释放。两臂请求峰值分配中位数均为 16,902,234,112 字节。继续沿用固定 16 个 token ID 重复至 128、单请求、Graph 预热一次的条件。这是相对优化后 gate/up 的直接增量；本次尚未做多工作负载服务验收。

首次采样钩子在后续 Decode 时记录了一行输入，覆盖了 128 行的 Prefill 样本。形状断言在计时前报错，见 first_run.log。修正仅捕获 128 行输入且断言每个模块只捕获一次。正式结果来自修正后的独立运行。

复现时使用 Prefill-09 ordered/ops.py 和相同构建产物，将其目录及仓库 src、benchmark、根目录放入 PYTHONPATH。在全新的空目录运行 trial.py 并使用 qwen38-quant 环境。微基准轮换第 0、15、32、63 层的输入与权重，每个 CUDA Event 区间 12 次投影。正式整机计时为 6 对 AB/BA，从加入请求至 20 token 完成并同步；初次模型加载及两次诊断在计时之外。
