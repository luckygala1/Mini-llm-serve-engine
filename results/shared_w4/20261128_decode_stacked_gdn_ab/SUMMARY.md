# RTX 5090 · 合并 GDN a/b 的 Decode GEMV

基线 commit `3cdb20ad4ff0e1f3d408dd7c1cd2e947581fb88c`。沿用公共 27B AWQ W4 权重和此前的 128/2048 Token 输入。之前的 2048 档 Nsight Graph trace 每次 Replay 有 96 个 N=48 Warp Reduce 节点，共 0.431 ms，分别来自 48 层的 a/b 投影。两者读取相同的输入，且投影行相互独立。

候选把 a/b 的量化码、scale 和 minimum 按输出行拼接，以已有的 Warp Reduce 运行一次 N=96 GEMV。原 a/b 模块保留对合并权重的行视图，继续支持多 Token 路径。候选在相同位置转成 BF16，之后沿用原 sigmoid、softplus 和 GDN 更新。无需新 CUDA kernel。

## 单层 Graph 配对

以九层真实量化权重进行轮换，旧臂两次 `48 × 5120`，新臂一次 `96 × 5120`，两臂计时包含 BF16 转换。Capture 后更换激活，Replay 输出有限且逐位相同。12 组交替顺序的 CUDA Event 配对全部更快。

| 基线 | 合并 | 配对中位降幅 |
|---:|---:|---:|
| 7.10 µs | 3.69 µs | 47.99%（12/12） |

这里测到的是单层 a/b 投影的 GPU 时间。整机 TPOT、Greedy ID 和逐步 logits 独立验证。

## 27B 稳态整机配对

同一进程、同一权重，原 SDPA 与正式的对称 MLP Vec4 在两臂均启用。两套独立 KV/GDN 池先各预热、Capture，随后每档 4 对交替 AB/BA，生成 256 greedy Token，按 #33 到 #240 的 CPU 可见边界测 207 步。两臂各档 39 份诊断 logits 有限且逐位相同，全部正式续文与归档的原 Mini 基线一致。正式样本每次 0 Capture、1 Reuse、255 Replay，INT4 Reference 为零，KV/GDN 释放通过。

| 输入 | 原 TPOT | 堆叠 a/b TPOT | 配对降幅 |
|---|---:|---:|---:|
| 128 Token | 16.0514 ms | 15.8006 ms | 1.57%（3/4） |
| 2048 Token | 19.3251 ms | 19.0569 ms | 1.39%（4/4） |

短档配对降幅范围 −0.35% 至 2.28%，长档 1.00% 至 2.43%。新 Mini 中位速度为 63.29 / 52.47 tok/s；同权重的已归档 vLLM 为 78.00 / 77.56，SGLang 为 89.75 / 89.22 tok/s。SGLang 长档续文不固定；跨引擎是独立运行。短档 CLI 不用于推导以上稳态效果。

## 接入与验收

Shared-W4 入口使用显式 `--stack-gdn-ab`。执行前验证两边各为 bias-free 48×5120 g128 Warp Reduce。对照测试确认两模块均使用合并存储的行视图。1 项 CUDA 测试运行通过，零跳过。CLI 核对 48 个 a/b 组及原 64 个对称 MLP gate/up 组，五次预热后请求各 0 Capture、1 Reuse、19 Replay，20 个输出均与归档原路径相同。断线期间的离线回归为 20 项通过和 2 项 CUDA 跳过，之后恢复远端并完成以上 GPU 验收。

可用 `gdn_ab_probe.py` 在同权重上复算算子 A/B。`gdn_ab_model.py` 复用上一轮的 `raw_decode.py` 和原 Mini 基准，须使用支持 `--symmetric-vec4` 的 group128 扩展。
