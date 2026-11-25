# RTX 5090 实测 MLP 后处理融合对 27B 引擎的影响

实测引擎 c785675769b0219eeb4be49a4772500e829f1805，质量脚本 b8ca278809ca10650725c1b7e022b16a76deb799。二者模型实现相同。NVIDIA GeForce RTX 5090，PyTorch 2.13.0+cu132，CUDA 13.2。Checkpoint index SHA256 为 11b031f8ca1654b9e93a89bcafa7ff56beffd6937293898b8984af5561fdd5b7。

前一轮合成输入上，64 层后处理在独立 Graph 中的中位耗时从 221.120 降至 52.384 µs。本轮两组均使用 decoder_w4、两种归一化融合与相同的 27B INT4 权重。唯一切换项为 --fused-gate-up，默认关闭。候选让 gate/up 投影返回 FP32，随后在一次 Triton 发射中按原顺序执行 BF16 转换、SiLU 及乘法。

固定 16-token prompt，每请求生成 20 token。计时第 3–20 个 token 的完整 engine.step，区间边界同步。诊断与计时分开，八轮交替 AB/BA。每个请求均释放资源，1 次 Capture、19 次 Replay，1 次 Prefill Eager；两组的 20 个 token 一致。正式计时剔除 Capture 和首次预热。

独立 Graph 诊断比较了 20 步完整词表的 logits，均有限，最大绝对差 0。捕获与预热阶段从 Python 观察到融合入口调用 256 次，该数仅作为入口命中证据。

| 轮次 | 原路径 ms/token | 融合 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 16.543 | 16.622 | 0.9953 |
| 2 | 16.554 | 16.544 | 1.0006 |
| 3 | 16.555 | 16.518 | 1.0022 |
| 4 | 15.531 | 16.494 | 0.9416 |
| 5 | 15.200 | 16.189 | 0.9389 |
| 6 | 16.287 | 16.172 | 1.0071 |
| 7 | 16.303 | 16.197 | 1.0066 |
| 8 | 16.273 | 16.230 | 1.0026 |

两组中位 TPOT 16.295 和 16.362 ms/token；配对中位比 1.0014×，候选更快 5/8 轮。独立中位数与配对估计方向不同，两轮候选明显变慢。这批数据不足以支持稳定的端到端收益。保留显式开关。

| 固定上下文 | 首选一致 | 最大 logit 绝对差 | 平均 KL |
|---|---:|---:|---:|
| wikitext2 | 512/512 | 0 | 0 |
| code | 64/64 | 0 | 0 |
| math | 64/64 | 0 | 0 |
| 全部 | 640/640 | 0 | 0 |

固定上下文使用独立 Eager teacher forcing，20 段各取 64-token prefix，再比较连续 32 个 Decode 位置。复现用 benchmark/benchmark_mlp_w4_engine.py --compare-epilogue 和 benchmark/check_decode_quality.py --epilogue-only，资源沿用前一轮 K/V 验收。
