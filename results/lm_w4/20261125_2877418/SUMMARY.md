# 全词表 LM Head 的四 warp GEMV

Step 16 中 LM Head 单次 GEMV 约 0.989 ms。其 K=5120 与 gate/up 相同，N=248320，输出行数显著更多，因此用真实 checkpoint 单独验证四 warp 的收益。候选保持完整词表与 FP32 累加后的 BF16 输出。基线包含已验收的 MLP 四 warp、Decoder 和 GDN 归一化融合，唯一改变的 Linear 经运行时检查是 lm_head。默认后端保持原状。

同一 RTX 5090、同一固定 16-token prompt。独立测量使用模型实际加载的 LM Head 权重、固定随机 BF16 输入、CUDA Graph 和 CUDA Events，包含适配器的 BF16 转换。完整引擎每请求生成 20 token，同步边界间统计第 3–20 个 token 的完整 engine.step。五轮交换顺序。质量实验单独运行。

| 项目 | 基线中位数 | 候选中位数 | 配对中位比 | 候选更快轮数 |
|---|---:|---:|---:|---:|
| 真实 LM Head，µs | 992.416 | 555.136 | 1.8156× | 5/5 |
| 完整 Engine，ms/token | 18.887 | 18.804 | 1.0227× | 3/5 |

两种模式生成序列一致，KV/GDN/Graph Session 均释放。20 个位置 logits 都有限，最大绝对差 0.031250。三域六个样本固定上下文对照共 96 个单 token 位置，top-1 一致 96/96，平均 KL 0.000000000。结果适用于所测短上下文。

运行入口为 benchmark/benchmark_mlp_w4_engine.py 的 --compare-lm-head 和 benchmark/check_decode_quality.py 的 --lm-head-only。传入与前一步相同的模型、checkpoint、prompt 或 chunks.npz 和新输出文件。归档同时保留 Git 快进时因已有未提交结果而退出的日志，随后独立工作树使用相同 SHA 完成全部 GPU 运行。

结论：真实权重的输出层单算子收益明确。完整引擎仅 3/5 轮更快，五轮比值范围 0.965–1.025。端到端改进的方向尚不稳定，保留候选为显式选项，不计入已确认的引擎加速。
