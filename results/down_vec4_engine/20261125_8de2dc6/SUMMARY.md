# 64 个 MLP down 投影使用向量读取的完整引擎验收

RTX 5090，2.13.0+cu132，CUDA 13.2。实测 8de2dc6e5961cc2923c97937442a137e2cc031d3。加载的 group128 扩展 SHA256 与上一轮单算子的二进制相同。先前单算子 down 在十轮中全部更快，配对中位降低 10.19%。本轮仅改变 64 个 .mlp.down_proj 的单 token GEMV；候选路由 64 个 vec4、336 个普通 W4、1 个 warp_reduce。两组使用相同的 BN32 Prefill、归一化融合、权重、输入和 Graph 配置。

固定 16-token prompt、每次生成 20 token，剔除 Prefill 与第一次 Decode 捕获后计时剩余 18 次 engine.step。同步位于区间边界，诊断在正式配对外进行。每次请求 1 Capture、19 Replay、1 Prefill eager，全部请求均回收。

固定生成的全部 token ID 相同，20 步 logits 均有限，最大绝对差 0.1875。

| 轮次 | 原 W4 ms/token | down vec4 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 15.252 | 15.428 | 0.9886 |
| 2 | 16.322 | 16.000 | 1.0201 |
| 3 | 16.310 | 15.983 | 1.0205 |
| 4 | 16.328 | 15.988 | 1.0212 |
| 5 | 16.314 | 15.890 | 1.0267 |
| 6 | 16.419 | 15.032 | 1.0923 |
| 7 | 16.333 | 16.011 | 1.0201 |
| 8 | 16.344 | 16.000 | 1.0215 |

完整引擎中位 TPOT 16.325 → 15.986 ms/token，配对中位比 1.0208×，配对中位延迟降低 2.04%，7/8 轮更快。

| 固定上下文 | 首选一致 | 最大绝对差 | 平均 KL | 平均 ΔNLL (nats) |
|---|---:|---:|---:|---:|
| wikitext2 | 504/512 | 3.625 | 0.0005713 | -0.001764 |
| code | 64/64 | 1.23328 | 0.0003305 | -0.000815 |
| math | 64/64 | 0.335938 | 0.0000334 | +0.001953 |
| 全部 | 632/640 | 3.625 | 0.0004934 | -0.001297 |

质量对照在独立 Eager teacher forcing 中运行。每段固定前缀 64 token，再比较 32 个相同上下文的预测。样本仅限这 20 段；短 prompt 的引擎速度与更长上下文需分别验证。

复现入口：benchmark/benchmark_mlp_w4_engine.py --compare-down-vec4 与 benchmark/check_decode_quality.py --down-vec4-only。真实 CLI 用 --gemv-backend decoder_down_vec4，配合 --fused-decode-norm 和 --fused-gdn-norm。
