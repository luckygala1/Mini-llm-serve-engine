# 单 token GDN gated RMSNorm 融合

RTX 5090 的 Step 16 记录将 576 个节点、每 token 约 0.660 ms 归于 48 层 GDN 的 gated RMSNorm。在已有 MLP 四 warp 和 5120 宽解码归一化的基础上，本步选择这段固定形状计算，将归一化、乘权重和 SiLU 门控合并，仍按原逻辑在归一化后和乘权重后分别舍入到 BF16。[历史归因](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/SUMMARY.md)

仅匹配连续 BF16 的 48×128 单 token 张量。每个 head 对应一个 Triton program。运行环境仍使用原有的 GDN 卷积和 recurrent primitive。诊断轮计到 192 次来自 warmup/capture 的 Python kernel 调用，确认候选进入实际模型路径；本轮没有采集节点时间线。历史 trace 的组件耗时不能直接与本轮 engine TPOT 相减。

## RTX 5090 实测

代码 1f9d0d1。两项真实 CUDA Replay 回归通过。单请求，同一 checkpoint 和 16-token prompt，完整 Graph 生成 20 token。诊断与计时分开，计时区间包含第 3–20 个 token 的完整 engine.step，两端同步，五轮交替顺序。

| 配对轮 | 基线 ms/token | 加 gated norm ms/token | 比值 |
|---|---:|---:|---:|
| 1 | 20.274 | 19.282 | 1.0514 |
| 2 | 20.262 | 19.277 | 1.0511 |
| 3 | 20.253 | 17.927 | 1.1298 |
| 4 | 20.274 | 19.223 | 1.0547 |
| 5 | 20.283 | 19.221 | 1.0553 |

中位 TPOT 从 20.274 降至 19.223 ms/token，配对中位比 1.0547×，配对延迟下降 5.19%。五轮均更快。 两组 token IDs 全部一致，KV、GDN 和 Graph Session 释放成功。逐位置 logits 有限，最大绝对差 0.187500、最大相对 L2 0.013492。

使用上一轮引擎测量命令，将比较选项换成 `--compare-gdn-norm`。CLI 中显式启用 `--gemv-backend mlp_w4 --fused-decode-norm --fused-gdn-norm`。

## 固定上下文质量

同一组真实 token，64-token prefill、16 个单 token Decode，每域两段，每个请求独立重建状态。分布对照为 Eager；上述 TPOT 为 Graph。质量脚本使用 `--gdn-only`。

| 域 | top-1 相同位置 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|
| wikitext2 | 32/32 | 0.0004683 | +0.000131 |
| code | 32/32 | 0.0001269 | -0.001287 |
| math | 32/32 | 0.0000495 | -0.000848 |
| 全部 | 96/96 | 0.0002149 | -0.000668 |

结论限于该短上下文和 96 个位置的小样本。保留显式开关。
