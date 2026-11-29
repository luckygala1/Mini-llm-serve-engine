# RTX 5090 · 长 Decode 原生 SDPA 并行度扫描

基线 `e6f9ead58138d40e1eb29cb3722a1c8bac7dec4f`，RTX 5090，驱动 610.57.04，PyTorch 2.13.0+cu132。上一轮 2048 输入的完整模型时间线中，Mini 的 16 层原生 SDPA 每步累计 2.004 ms，vLLM 的 split-K Attention 核心为 0.285 ms。[同权重时间线](../20261129_decode_mini_vllm_nodes/SUMMARY.md)

当前路径每个 KV 头共享六条 Query 并把 V 的 256 列分成四路。本轮把 V 扩展到 8、16、32 路，另将每个逻辑 Query 组减至 3、2 或 1 行。V 拆分保留 Q/K 的广播视图。额外 Query 分组需要复制 V 布局和 Q 视图，计时包含这两项成本。所有变体沿用同一个 PyTorch CUTLASS SDPA 入口与原 128-key tile 路径。[PyTorch 分派实现](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/attention.cu#L1587-L1621)

## GPU 结果

单层 BF16，24 个 Q 头，4 个 KV 头，D=256，16-token page，144 页固定 Graph bucket。八个有效长度为 2047、2048、2049、2111、2176、2177、2241、2304。每次 Replay 更换输入和非连续物理页映射，未使用页填入 NaN。10 条路径全部 Capture 成功，80 个输出有限，均与当前路径逐位相同。检查通过的项目还包括 Replay 输出地址和 KV 写入。

在有效长度 2177 下，用 CUDA Event 做十轮轮转顺序配对，每臂每轮 100 次 Replay。表中配对变化是逐轮相对旧路径变化的中位数，正值表示加快。耗时含 KV 写入、gather、Attention 以及必要的布局拷贝。

| V 拆分 × 每组 Query 行数 | 中位 / µs | 配对降幅 | 更快 |
|---|---:|---:|---:|
| 当前路径 4×6 | 133.16 | 基线 | — |
| 4×6 独立实现 | 133.16 | +0.002% | 6/10 |
| 8×6 | 132.97 | +0.150% | 10/10 |
| 16×6 | 133.14 | +0.015% | 9/10 |
| 32×6 | 133.58 | −0.315% | 0/10 |
| 4×3 | 141.52 | −6.251% | 0/10 |
| 4×2 | 145.44 | −9.218% | 0/10 |
| 4×1 | 151.59 | −13.825% | 0/10 |
| 8×3 | 141.42 | −6.200% | 0/10 |
| 8×2 | 145.44 | −9.205% | 0/10 |

扩大 V 拆分没有取得足以缩小跨引擎差距的收益。测试的 Query 拆分与其布局拷贝组合全部退化，因此结束这一配置分支。模型入口继续使用 V 四路。此次是合成分页输入预检，只能确定上述单层结果。下一步将分别核对跨 key tile 的 QK、分母递推和 P×V FP32 累加，寻找能保留实际 BF16 结果的上下文并行实现。

复现时将仓库 `src` 和上轮 [V 拆分实验目录](../20261128_decode_attention_value_width) 加入 `PYTHONPATH`，用 RTX 5090 环境运行当前目录的 `preflight.py --output NEW_PATH.json`。原始远端目录为 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-parallel.ASeDzo`。本目录保存代码、原始 GPU 日志和全部配对数据。
