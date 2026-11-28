# RTX 5090 · 直接分页 Attention 的固定续文校验

单份 down 权重版本 `06dcea58be25d3b1324d395a5450410122e828de` 的 2048 输入 GPU 时间线记录了 SDPA 与 KV gather 每步累计约 3.006 ms。对照路径为现有 fused gather + BF16 SDPA。候选为此前归档的 [Split Paged](../20261128_raw_decode_baseline/paged_split.py)，直接读取 Block Table 的物理分页并在第二个 kernel 汇总分片。

同一进程加载一份已校验 SHA256 的公共 27B AWQ 权重。两臂独立初始化 KV Cache、GDN State 和 CUDA Graph，分别用完全相同的 128 / 2048 token prompt 和已归档的 40 个输出 ID 驱动。其中第一个 ID 来自相同 Prefill，随后每一步复制 Graph 输出的完整 logits 并记录实际 Argmax。引擎的诊断包装器在 readback 后提交固定 teacher ID，并在下一次 Replay 前使 GPU feedback 重新从这个 ID 初始化。每臂每档 1 Capture、39 Replay，INT4 Reference 0 次，请求资源检查通过。诊断额外读取 Tensor 和重置 feedback，因此不报告其延迟。

| Prompt | 有限的同上下文比较 | Argmax 一致 | Logits 逐位一致 | 最大绝对误差 | 最大 relative L2 |
|---|---:|---:|---:|---:|---:|
| 128 token | 39/39 | 39/39 | 0/39 | 3.25 | 18.83% |
| 2048 token | 39/39 | 38/39 | 0/39 | 14.28125 | 34.84% |

2048 输入的第 21 个输出，在相同历史下再次出现 15 → 22。对照的 top-1 margin 为 0，两个 token 的 logits 均为 19.375。候选给 token 22 更高的 0.125 margin。此步最大绝对误差 0.125，relative L2 0.584%。误差峰值出现在第 25 个输出，当步 Argmax 仍相同。这个诊断确认了第 21 步的分叉在相同输入历史下发生。各层 attention、KV 和 GDN 中误差的传播尚未分解。

本候选仅保留实验记录。单 token 真实模型的主路径继续采用 fused gather + SDPA。后续候选应先对比相同 Q/K/V 与有效位置的逐层输出，再用固定续文和自由生成验证整机正确性。
