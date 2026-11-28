# RTX 5090 · 合并 GDN a/b 的 Decode GEMV

基线 commit `3cdb20ad4ff0e1f3d408dd7c1cd2e947581fb88c`。沿用公共 27B AWQ W4 权重和此前的 128/2048 Token 输入。之前的 2048 档 Nsight Graph trace 每次 Replay 有 96 个 N=48 Warp Reduce 节点，共 0.431 ms，分别来自 48 层的 a/b 投影。两者读取相同的输入，且投影行相互独立。

候选把 a/b 的量化码、scale 和 minimum 按输出行拼接，以已有的 Warp Reduce 运行一次 N=96 GEMV。原 a/b 模块保留对合并权重的行视图，继续支持多 Token 路径。候选在相同位置转成 BF16，之后沿用原 sigmoid、softplus 和 GDN 更新。无需新 CUDA kernel。

## 单层 Graph 配对

以九层真实量化权重进行轮换，旧臂两次 `48 × 5120`，新臂一次 `96 × 5120`，两臂计时包含 BF16 转换。Capture 后更换激活，Replay 输出有限且逐位相同。12 组交替顺序的 CUDA Event 配对全部更快。

| 基线 | 合并 | 配对中位降幅 |
|---:|---:|---:|
| 7.10 µs | 3.69 µs | 47.99%（12/12） |

这里测到的是单层 a/b 投影的 GPU 时间。整机 TPOT、Greedy ID 和逐步 logits 独立验证。
