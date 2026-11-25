# GDN 输入投影的四 warp 路由

Step 16 按真实节点和 NVTX 归因，48 个 QKV 投影和 48 个 Z 投影的 GEMV 每步合计 3.388 ms。两类矩阵输入列数均为 5120，与 MLP gate/up 共用量化布局。假设相同的按组四 warp 归约也能提高这些形状的效率，实验保留输出投影与 A/B 门控的旧路由。历史归因使用当时的 baseline kernel，不能直接与本次引擎 TPOT 相减。[节点明细](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/kernel_breakdown.csv)

运行时逐模块检查记录了全部 96 个变化名称。两组固定 MLP w4、普通及 gated RMSNorm 融合，LM Head 均走原 warp_reduce。QKV 为 10240×5120，Z 为 6144×5120。模型加载一次，使用相同 16-token prompt。每请求 20 token，时间区间为完整 engine.step 生成第 3–20 个 token，边界同步，排除 capture 和诊断。

| 配对轮 | 基线 ms/token | 候选 ms/token | 比值 |
|---:|---:|---:|---:|
| 1 | 20.773 | 18.931 | 1.0973 |
| 2 | 20.774 | 18.942 | 1.0967 |
| 3 | 20.740 | 16.301 | 1.2723 |
| 4 | 19.446 | 17.783 | 1.0935 |
| 5 | 19.470 | 17.940 | 1.0853 |

两组中位数 20.740、17.940 ms/token。配对中位比 1.0967×，配对中位延迟降低 8.82%，更快轮数 5/5。生成 token 相同，KV/GDN/Graph Session 均释放。固定生成序列的逐位置 logits 最大绝对差 0.189453。

| 固定上下文 | 一致 top-1 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|
| wikitext2 | 32/32 | 0.00060204 | -0.002741 |
| code | 32/32 | 0.00029675 | +0.000554 |
| math | 32/32 | 0.00006136 | +0.004308 |
| 全部 | 96/96 | 0.00032005 | +0.000707 |

三域评估为独立 Eager teacher forcing，所有请求使用相同真实上下文。短上下文结论保留显式选项。复现沿用前一步模型、checkpoint 和 prompt；性能脚本传 --compare-gdn-inputs，质量脚本传 --gdn-inputs-only，CLI 可选 --gemv-backend mlp_gdn_w4。
