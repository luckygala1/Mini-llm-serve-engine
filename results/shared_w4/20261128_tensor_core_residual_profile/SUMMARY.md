# 公共 AWQ · 应用 MLP 与后段 GDN 优化后的 Prefill 时间线

使用 RTX 5090、公共 27B AWQ 权重、128 输入和 20 输出。两次诊断加一次早期正式请求在捕获范围外。第四次请求只采集第一个 Engine step，候选在该步共切换 264 个实际投影。四次请求 Token IDs 均与同权重基准相同。

Nsight 捕获 4971 个 GPU kernel，NVTX 通过实际 launch correlation 覆盖 497 个投影。GPU kernel 时间并集为 300.624 ms，首尾跨度 330.620 ms，内部间隙 29.997 ms。当前带标记 trace 与早期标量路线的 kernel 统计具有诊断用途。完整请求降幅取独立 A/B。

| 仍使用标量 CUDA 的投影 | 调用 | GPU 累计 ms |
|---|---:|---:|
| Attention Q | 16 | 44.304 |
| 前半层 GDN QKV | 24 | 35.465 |
| 前半层 GDN z | 24 | 29.610 |
| Attention O | 16 | 27.028 |
| GDN b | 48 | 24.071 |
| GDN a | 48 | 24.056 |
| 前半层 GDN 输出 | 24 | 23.244 |

Attention Q 和 O 共耗时 71.332 ms，占该次 kernel 时间的 23.73%。二者形状为 12288×5120 与 5120×6144，均在当前 BN32 路径。基于已有的 ordered kernels，优先对照 BM16、BM32、BM64，在保持当前累加结果的条件下探索减少行块重复解包。MLP 三类投影在新路由中总计 55.769 ms。

首次运行时采集入口命名为 profile.py，遮蔽了 Python 标准库 module，torch 导入失败。更名后在独立目录成功运行，保留原错误。完整 GPU trace 和投影映射已归档，二进制及 SHA256 均保留于远端 /workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/tensor-core-residual-profile/verified。
