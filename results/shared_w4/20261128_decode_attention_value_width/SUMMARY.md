# RTX 5090 长 Decode 原生 SDPA V 输出维拆分

使用 `7737258dbf1ddd76ae61577c5c66235574cbf2a5` 对应的 Shared-W4 27B 引擎和打包 BF16 LM Head，RTX 5090，PyTorch 2.13.0+cu132。已集成栈的 32 次长档 Replay 显示 16 层 CUTLASS SDPA 每步累计 2.732 ms，实际单层网格为 1 × 4 × 1。长档 KV gather 另占 0.119 ms。 [基线 GPU 节点](../20261128_decode_lmhead_single/nodes.json)

候选用零步长广播 Q/K，在每个 KV 头内将 256 列 V 划给两路或四路逻辑头。GPU 仍调用 PyTorch 原生 CUTLASS SDPA，同样的逻辑位置、物理页和 BF16 KV。每路读取独立 V 列，输出直接按原列顺序解释。每路重复 QK 计算。列拆分改变线程块可独立处理的工作，实际硬件收益来源尚未通过独立计数器拆解。 [原生分派和输出形状](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/attention.cu#L1587-L1621)

## 真实 Q/K/V

1、2、4 路均通过 5 个长度的 CUDA Graph 预检，包括有效长度 2047、2048、2049、2176、2241，替换 Q/K/V、改变物理页映射、NaN 填充保护、正确 K/V 写入和固定输出地址。15 个预检输出全部逐位一致。

用同权重真实模型抓取 6 个位置、16 层的 96 份 Q/K/V。基线 Graph 的 175 个生成 ID 与打包 LM Head 历史结果相同。三种布局在 96 份实际输入上均逐位匹配原 Compact KV。下表来自首层的 10 组轮换顺序配对 CUDA Event 计时，每轮 100 次 Replay，核对了 Capture/Replay 和 Eager 位值。

| 路径 | #25 单层中位 | #175 单层中位 | 第 #25 / #175 配对降幅 |
|---|---:|---:|---:|
| Compact KV | 178.21 µs | 178.31 µs | 基线 |
| V 1 路 | 174.12 µs | 174.13 µs | 2.29% / 2.39% |
| V 2 路 | 137.31 µs | 137.33 µs | 22.94% / 22.91% |
| V 4 路 | 134.66 µs | 135.17 µs | 24.43% / 24.23% |

候选每个位置 10/10 配对更快。V 1 路控制臂切换了 mask 布局，用于区分原生调用布局与 V 输出维拆分的影响。采用最快的四路做完整模型配对。

## 整机稳态 Decode

同一进程加载一份 27B 权重，两臂持有各自的 KV/GDN 和 Graph 池。唯一区别是长档 Decode Attention。固定 2048 输入、256 输出，CPU 可见 #33 到 #240 的 207 步计入 TPOT。四组交替 AB/BA，不计 Prefill、Capture、预热或逐步同步。

| 轮次 | Compact KV | V 四路 |
|---|---:|---:|
| 1 | 15.0377 ms | 14.3901 ms |
| 2 | 15.0911 ms | 14.4012 ms |
| 3 | 15.0207 ms | 14.4152 ms |
| 4 | 15.1165 ms | 14.4555 ms |
| 中位 | **15.0644 ms** | **14.4082 ms** |

配对中位降幅 **4.34%**，四组全部更快，逐对降幅 4.31%、4.57%、4.03%、4.37%。基线和候选的 8 次计时请求，各 256 个输出均与同权重历史 Mini 和 vLLM 一致。每个请求 255 Replay、1 Reuse、0 Capture，16 次 Eager 来自 Prefill，INT4 Reference 为零，KV/GDN 和活跃 Graph 释放正常。

| 2048 输入，Mini 当前实验及外部历史对照 | TPOT | tok/s |
|---|---:|---:|
| Mini V 四路 | 14.4082 ms | 69.40 |
| vLLM 0.34.0 | 12.8927 ms | 77.56 |
| SGLang 0.5.23 | 11.2083 ms | 89.22 |

外部数据来自相同权重、固定 Prompt 和计时窗口的历史独立运行。SGLang 长档三次从第 21、21、47 个输出开始分叉。Mini 当前长档 TPOT 比最初同权重的 Mini 降低约 26.1%，比历史 vLLM 高约 11.8%。短档沿用上一轮打包 LM Head 的历史记录，本轮四路候选仅实测长档。 [外部原始对照](../20261128_raw_decode_baseline/SUMMARY.md)

## 两份独立长输入与数值

| 输入 | 生成 token | Decode logits 逐位相同 |
|---|---:|---:|
| 固定 WikiText 2048 | 256 / 256 | 255 / 255 |
| WikiText row 0, offset 0 | 128 / 128 | 127 / 127 |
| WikiText row 2, offset 1024 | 128 / 128 | 127 / 127 |

509 份 Decode logits 全部有限且逐位相同，三份长输入均无 Argmax 或生成 token 分叉。后两份输入来自此前 Flash 分叉复核使用的固定窗口，完整 ID 和数据集哈希在 `heldout_inputs.json`。两份独立输入仅用于数值，不计入性能表。

本次目录包含测量代码、源码校验值、原始每步时间戳、逐层输出统计和校验报告。候选通过独立实验驱动运行。正式 Shared-W4 CLI 接入、路由与合并后的节点采样尚未执行。
