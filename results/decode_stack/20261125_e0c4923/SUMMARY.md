# RTX 5090 单请求 Decode 累计验收

先前各步各有同轮基线，硬件时钟与运行噪声会波动，分步加速不能相乘作为总体加速。本次在同一个已加载 Qwen3.8-27B GPTQ+MSE INT4 模型上直接交替切换首尾配置。先检查两个诊断请求，随后 8 轮配对，AB/BA 各四次。每个请求新建状态和 Graph。

两组都已启用完整 Decode CUDA Graph、graph_paged Attention 和 BN32 Prefill。基线 401 个 Linear 使用原始 INT4 GEMV、普通 PyTorch 归一化；候选 192 个 MLP 和 96 个 GDN 输入投影使用 group128_w4，余下 113 个使用 warp_reduce，同时启用 Decoder 与 GDN gated RMSNorm 融合。未包含端到端收益不稳定的 LM Head 四 warp 候选。每个请求的分流和开关都记录在 engine.json。

## 完整引擎性能

固定 16-token prompt，贪心生成 20 token。计时覆盖第 3–20 个 token 的完整 engine.step，包括调度、回读和最后一次释放。区间两端同步，排除加载、Prefill、首次 Capture、预热和逐步质量诊断。输出速率取 1000 / 中位 TPOT，仅代表此稳态窗口。

| 配对轮 | 原始 ms/token | 优化 ms/token | 同轮比 |
|---|---:|---:|---:|
| 1 | 26.996 | 17.245 | 1.5654 |
| 2 | 27.791 | 17.604 | 1.5787 |
| 3 | 28.124 | 17.676 | 1.5911 |
| 4 | 27.215 | 17.603 | 1.5460 |
| 5 | 27.425 | 17.610 | 1.5573 |
| 6 | 27.796 | 17.609 | 1.5785 |
| 7 | 27.809 | 17.606 | 1.5795 |
| 8 | 27.828 | 17.607 | 1.5805 |

两组中位 TPOT 分别为 27.794 和 17.606 ms/token，对应 35.98 和 56.80 tokens/s。配对中位加速 1.5786×，配对中位延迟下降 36.65%；8/8 轮更快，配对比范围 1.5460–1.5911。

同一固定 Prompt 的输出 20 IDs 完全一致，所有受测请求均有一次 Capture、19 次 Replay、一次 Prefill Eager，KV/GDN/Graph Session 均释放。诊断 logits 均有限，最大绝对差 0.218750、最大相对 L2 0.014716。

## 固定上下文的分布对照

使用固定 tokenized chunks 中全部 20 行，每行取前 64 token 作 prompt，逐步喂入相同真实 token，比对其后 32 个单 token Decode 位置。采样位置为每行开头的小段，不能作为整套语料 PPL 或自由生成质量测试。此诊断为 Eager；上面的正式延迟为 Graph。

| 域 | 比较行数 | 一致 top-1 | 平均 KL | ΔNLL (nats) |
|---|---:|---:|---:|---:|
| wikitext2 | 16 | 508/512 | 0.0006018 | -0.002290 |
| code | 2 | 64/64 | 0.0002678 | +0.003335 |
| math | 2 | 64/64 | 0.0000958 | +0.001170 |
| 全部 | 20 | 636/640 | 0.0005178 | -0.001382 |

复现：benchmark/benchmark_mlp_w4_engine.py 和 benchmark/check_decode_quality.py 均增加 --cumulative。传入验收模型与 checkpoint、原固定 prompt 或 chunks.npz，并指定全新输出文件。完整文件包含实际运行 SHA、环境、checkpoint 和数据指纹、每轮计时及逐位置数值。

## 迭代证据

| 改动 | 选择依据与单步结果 |
|---|---|
| 量化 MLP 投影 | [块大小扫描](../../int4_gemv_group128_sweep/20261125_135931_crUkve/SUMMARY.md)，[192 个投影接入引擎](../../mlp_w4_engine/20261125_ead41d0/SUMMARY.md) |
| 隐藏层 RMSNorm | [单 token 归一化融合的配对结果](../../decode_rmsnorm/20261125_dfbd7a3/SUMMARY.md) |
| GDN gated RMSNorm | [保留 BF16 舍入顺序的融合与质量对照](../../gdn_norm/20261125_1f9d0d1/SUMMARY.md) |
| LM Head 候选 | [算子加速明确，端到端结果波动；未纳入本轮](../../lm_w4/20261125_2877418/SUMMARY.md) |
| GDN 输入投影 | [96 个输入投影的增量收益与质量检查](../../gdn_inputs/20261125_dd893a1/SUMMARY.md) |

从已构建扩展的仓库根目录执行下列命令。两个输出路径须为新文件。

```bash
PY=/workspace/venvs/qwen38-quant/bin/python
MODEL=/workspace/models/Qwen3.8-27B
CKPT=/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21
PROMPT=/workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt
CHUNKS=/workspace/reference/token-rush/data/quality/chunks.npz
"$PY" benchmark/benchmark_mlp_w4_engine.py --cumulative --model "$MODEL" --checkpoint "$CKPT" --prompt "$PROMPT" --output /tmp/stack-engine-new.json
"$PY" benchmark/check_decode_quality.py --cumulative --model "$MODEL" --checkpoint "$CKPT" --chunks "$CHUNKS" --output /tmp/stack-quality-new.json
```
