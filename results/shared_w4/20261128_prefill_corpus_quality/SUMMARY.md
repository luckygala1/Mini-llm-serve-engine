# 公共 27B AWQ · Tensor Core Prefill 的多语料数值检查

RTX 5090，同一公共权重及 CUDA Decode 路径。Token Rush 的 `chunks.npz` 按 wikitext2、code、math 分别展平，各取四个间隔均匀、互不重叠的 128-token 窗口，另外复用固定重复 Prompt 作对照。记录语料 SHA256、原数组形状及各窗口 token SHA256。用同一个已加载模型依次执行四条路径，共 52 个请求。每次生成 20 个 greedy token，检查每步最后位置 248320 维 logits 有限且 argmax 等于采样结果，以及 Graph 1 Capture / 19 Replay、资源回收和零 Reference。诊断时间不作为性能样本。

下表只统计 12 个语料输入。逐步 logits 只比较到第一个不同 Token 的采样时刻，后续序列上下文已经不同。相对 L2 与 KL 是 logits 及其概率分布的诊断指标。

| 比较 | 20-token 全序列一致 | Prefill 相对 L2 中位 | Prefill 最大相对 L2 | 同上下文最大相对 L2 | 同上下文最大 KL |
|---|---:|---:|---:|---:|---:|
| 原 CUDA → MLP Tensor Core | 11/12 | 1.35% | 2.32% | 23.40% | 0.00593 |
| 原 CUDA → MLP + 后 32 层 GDN | 11/12 | 1.44% | 2.76% | 31.49% | 0.00594 |
| MLP Tensor Core → MLP + 后 32 层 GDN | 10/12 | 1.23% | 1.90% | 10.28% | 0.00270 |
| MLP Tensor Core → MLP + 全量 GDN | 11/12 | 1.39% | 2.22% | 13.87% | 0.00438 |

所有分叉都出现在 wikitext2，第 7 个输出。原 CUDA 与仅 MLP 在窗口 511 从相同上下文分别采样 310、87598，原 CUDA 第 7 步 top-2 margin 为 0。原 CUDA 与后段方案在窗口 340 分别采样 5849、554，原 CUDA margin 为 0.0625。仅 MLP 与后段方案的两个分叉是这两个窗口。固定重复 Prompt 的各路径 20 个 Token 均相同，但全量 GDN 相对仅 MLP 仍复现此前最高 56.73% 的相对 L2。

这些样本证明仅 MLP 路径已有可观测的输出差异，限制 GDN 层数也无法保证全序列一致。在当前覆盖下，后段和全量候选均保持实验性质。下一轮可复用所有相同输入，采用 teacher forcing 在分叉后继续比较同上下文 logits，并结合更大语料的 KL、NLL 或任务指标验证质量。要求逐位等价的路径需要保持 CUDA 的累加舍入语义。

两次预检最初假定三组语料各有至少四个原始行，code 和 math 实际各为两行。保留失败日志，正式采样前改为展平并在加载模型前验证窗口。运行 python3 analyze.py 可重算统计。
