# 长上下文 Decode 的 SDPA V 输出维拆分

最新已归档的长档时间线中，16 层 CUTLASS SDPA 平均占用 2.675 ms/步，单层网格是 1 × 4 × 1。此前拆分 Query 头的最快方案只降约 2.38% 单层时延。全层 Flash Split-8 在较早的单一长 Prompt 中显著提速，扩展到另一份真实长 Prompt 后出现了 token 分叉。 [GPU 节点](../20261128_decode_gdn_ab_gates/stacked-nodes.json) · [Query 头并行与 Flash 实验](../20261128_decode_attention_head_parallel/SUMMARY.md) · [Flash 分叉复核](../20261128_decode_flash_error_trace/SUMMARY.md)

候选将每个 KV 头的 256 列 V 划为 2×128 或 4×64。逻辑头各读相同的 Q/K 和 mask，V 使用原存储的独立列视图。原生 ATen 允许 Q/K 与 V 的末维不同，输出按实际 V 末维分配。候选可能增加单层并行度并减少每个 CTA 的 V 工作量，同时会重复 QK 计算。还需实测实际 kernel、时延和 BF16 舍入。 [对应 ATen 分派源码](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/attention.cu#L1587-L1621)

## 已完成

使用本机 PyTorch 2.14.1 CPU 验证 1、2、4 路布局。含非连续 Q、按头掩码和不同有效长度。三项均保留输入存储地址，Q/K 广播使用零步长，V 拆分输出重组与未拆分 FP64 参考一致。GPU 预检及真实 Q/K/V 脚本已通过 Python 语法检查。

## 5090 验收

以下步骤在独立工作区执行。将已归档的 [Packed LM Head 实验补丁](../20261128_decode_lmhead_single_first/candidate.patch) 应用于对应基线。使用已编译的 Shared-W4 INT4 扩展及 Packed LM Head SM120 扩展，确认 RTX 5090 空闲。

```bash
export PYTHONPATH="$repo/src:$repo/benchmark/external_engines"
for slices in 1 2 4; do
  "$python" "$experiment/replay_preflight.py" \
    --value-splits "$slices" --output "$run/preflight_$slices.json"
done
"$python" -u "$experiment/probe.py" \
  --model "$model" --prompt-artifact "$prompt" \
  --baseline "$packed_head_retest_json" --output "$run/real_qkv.json"
"$python" "$experiment/review_probe.py" "$run/real_qkv.json" > "$run/summary.json"
```

预检覆盖五个有效长度、变化的物理页和固定 Graph 输出地址，确认 K/V 写入及有限输出。真实数据取六个位置与 16 个 Attention 层，共 96 份 Q/K/V，核对 BF16 位模式和 FP64 误差。在输出 #25、#175 各做十组实际 CUDA Event Replay 计时，先验证捕获输出与同输入 Eager 逐位一致。算子数据与整机 TPOT 分开解释。准备后的方案尚无 RTX 5090 数值或性能结果。
