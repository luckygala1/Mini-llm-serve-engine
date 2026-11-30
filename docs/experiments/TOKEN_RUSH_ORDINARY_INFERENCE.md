# 普通推理优化对照

以 Mini 的 `941660459b8053ec5839afe021fc3fc56056ea00` 为审查基线，使用同一张 RTX 5090 和公共 Shared-W4 27B 权重。最终对照采用 vLLM 和 SGLang 的普通推理。Token Rush 步骤取自 [Token Rush 开发进度](https://github.com/zyhector/token-rush/blob/main/docs/progress.md)。

| Token Rush | Mini 的路径与证据 | 本轮范围 |
| --- | --- | --- |
| 1 环境与权重 | 同公共 W4 权重和配置，逐次核对哈希 | 冻结硬件、权重和版本 |
| 2 推理引擎骨架 | Scheduler、Hybrid Runner、Paged KV、GDN Slot | 复用 |
| 3 INT4 GEMV | Group128 W4、Vec4、形状路由、Gate/Up 和 Down 专用布局 | 用最新节点追溯主要耗时 |
| 4 CUDA Graph | 单请求 Greedy Decode、稳定元数据、Graph 复用 | 各候选保持 Replay 验收 |
| 5 整机正确性 | 固定输入和固定续文 logits、有限性、贪心输出、状态回收 | 各选中 Decode 路径逐位验证 |
| 6 GDN 与 Norm 融合 | A/B Gate 和辅助 Stream、Conv Pack、Gated RMSNorm、FLA | 原地更新已验证 FLA 状态，去除每步 48 次 3 MiB D2D 拷贝 |
| 7 Attention 融合 | 有序 Q/K、Partial RoPE、Varlen SDPA、Paged K8 | 直接写物理分页 KV，长档合并输出 gate |
| 8 投影合并与 Split-K | A/B、QKV/Z、Gate/Up 已合并，残差 RMSNorm 已融合 | 三种投影布局的 FP32 partial 均退化，保留原路由 |
| 9 FP8 KV 和 Prefill Attention | BF16 Paged KV，Prefill 使用当前缓存路径 | FP8 延后，P0 目标是 INT4 Linear 的 Tensor Core 路由 |
| 10 Graph 内 Sampling | Graph 内 Greedy，随机采样走普通 Sampler | 随机采样入 Graph 延后 |
| 11 GEMV 配置重选 | W4/W8/W16、向量加载、固定 Down CTA | 保留形状实测证据和负结果 |

16 个 Attention 层各有 4 个 KV heads、每 head 256 个元素，BF16 K/V 的理论数据容量为每 token 64 KiB。2048 token 对应 128 MiB，32,768 token 对应 2 GiB，均未计分页尾部、缓存元数据、GDN 状态与 Graph 池。FP8 理论上减半基础 KV 数据字节。引入前需要独立校验量化 scale、分组、在线写入、Paged K8 读取和长上下文精度。

随机采样入 Graph 需要固定设备侧采样参数和可重放 RNG 状态，并验证请求隔离、fallback 恢复、EOS 及重复运行的 seed 语义。冻结版基准继续使用 Greedy。


## 已归档的实机数据

- Tensor Core Prefill 借用原有 INT4 解包和 BF16 GEMM，按物理布局读权重。5090 上 49–2048 token 已生效档的 TTFT 降低 57.4%–64.4%。7 档 42 对贪心输出匹配，Teacher Forcing 139/140 Argmax 匹配，Mathematics 的局部全 logits 偏差仍明显。开关保持可选。[实测及数值离群复算](../../results/shared_w4/20261130_tensor_core_prefill_route/SUMMARY.md)
- 有序 Q/K 准备写入 GPU 给出的实际分页 KV slot。128/2048 token 分别降低稳态 TPOT 0.65%/0.67%，各 6/6。510 步完整 logits 逐位一致，Nsight 证实每步少 32 个写入节点。[分页 KV 实测](../../results/shared_w4/20261130_attention_direct_paged_kv/SUMMARY.md)
- 三引擎的初始对照在同卡、同权重、相同 Prompt 和第 #33–#240 输出间隔上进行。此前 128/2048-token 档 Mini 为 11.126/11.231 ms/token，vLLM 为 12.853/12.910，SGLang 为 11.142/11.218。SGLang 长档输出存在分叉。[审查基线](../../results/shared_w4/20261129_decode_attention_exact_norm/SUMMARY.md)

- Paged K8 的 merge 直接写出门控 BF16 向量。真实 2048 档 TPOT 降低 0.51%，5/6 更快，255 步 logits 逐位一致。实际长档 Graph 去除 32 个 gate 节点，各档微基准使用的寄存器数始终为 40，无 spill。[归约和 gate 报告](../../results/shared_w4/20261130_attention_paged_gate/SUMMARY.md)
- GDN 复用安装版 FLA Kernel，把 FP32 状态原地写回相同地址。真实 128/2048 档分别降低 TPOT 1.69%/1.35%，各 6/6。Nsight 核实每步消除 48 次 3 MiB D2D，原拷贝累计 73.42 µs 每步。510 步 logits 逐位一致。[GDN 边界和验收](../../results/shared_w4/20261130_gdn_inplace_state/SUMMARY.md)
- 三种投影布局的 Split-K 小型对照中，候选全部 36 对慢于原路径，六个配置分别退化 3.36%–42.69%。当前基础 GEMV 每次已发出 5120 CTA，额外的 FP32 partial 会增加逻辑写读量以及 Norm epilogue 耗时。保留为独立实验。[Split-K 负结果](../../results/shared_w4/20261130_split_k_residual/SUMMARY.md)

## 冻结配置

使用 RTX 5090 SM120、驱动 610.57.04、PyTorch 2.13.0+cu132、BF16 Paged KV、单请求 Greedy Graph、固定 256 输出、关闭前缀缓存。权重为同一公共 Shared-W4 g128，实际配置、权重和扩展哈希写入各阶段 JSON 或 manifest。稳定 Decode 组合使用直接 KV 写入、Paged K8 输出 gate、FLA 原地状态，继续使用现有 Down 与输出投影 GEMV 和 Residual RMSNorm。Tensor Core Prefill 路由单独选择，正确性严格的组合验收使用现有有序 GEMM。

完整验收配置由以下命令运行。需在包含已编译 Shared-W4 扩展的冻结源码工作区执行，参数中的 Prompt 文件为校验过的历史 16-token artifact。外部引擎环境沿用固定基线。

```bash
bash experiments/token_rush_ordinary_inference/run_gpu.sh \
  /workspace/token-rush-final-new \
  /workspace/shared-w4-f2e0cac-1t3hpf0o \
  /absolute/path/to/fixed_prompt.pt \
  results/shared_w4/20261129_decode_attention_exact_norm/integrated/mini.json \
  --paged-output-gate --inplace-gdn-state
```

常规 Shared-W4 Benchmark CLI 的三个显式新增开关为 `--fuse-decode-kv-write`、`--fuse-paged-k8-gate` 和 `--inplace-gdn-state`。它们分别依赖既有的有序 Attention 准备、Paged K8、GDN Conv Pack 和融合 A/B gate。实验 Prefill 入口为 `--tensor-core-prefill mlp-gdn-upper-half`。


## 冻结验收

内部 128/2048 token 两档稳态 TPOT 的六组配对降幅为 2.31%/2.66%，共 12 对全部更快。510 步完整 BF16 Decode logits 逐位一致。与同卡 vLLM 相比，两档 TPOT 中位数降低 14.71%/15.02%，与 SGLang 相比降低 1.31%/1.85%。短档三引擎 Token IDs 全匹配，长档 SGLang 有分叉。Mini 的两档全请求 E2E 仍高于两个外部对照，稳定配置的 TTFT 是主要差距。Tensor Core 的独立 TTFT A/B 使用自身固定语料和准确性验证。

[整机验收、跨引擎 TTFT 与 E2E](../../results/shared_w4/20261130_token_rush_ordinary_inference/SUMMARY.md) · [简历与面试材料](TOKEN_RUSH_PROJECT_BRIEF.md)。
