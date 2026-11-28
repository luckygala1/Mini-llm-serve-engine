# RTX 5090 · 复核 #175 分叉与 SDPA 归约次序

基线 `c07b022050c4cb880315fac7b95be626fc1ddb1a`，同一公共 27B AWQ 权重、相同 128 / 2048 token prompts、BF16 KV。基线环境 RTX 5090 SM120、驱动 610.57.04、PyTorch 2.13.0+cu132。

## 第 175 个输出

四条路径共享同一个模型进程，各用独立 KV、GDN 和 Graph 池，用同一组强制续文完成 174 次 Replay。参考中 token 2830 的 logit 为 17.75，998 为 17.625。仅在当前步使用候选或仅此前使用候选，998 均变为 17.75，Argmax 均选 998。参考与三条候选的首个 Argmax 差异都在 #175。全部候选的 2830 logit 均为 17.75。

| 候选替换范围 | #175 最大绝对误差 | Relative L2 | 输出 |
|---|---:|---:|---:|
| 仅当前步 | 0.125 | 0.8310% | 998 |
| 仅历史步 | 0.125 | 0.8272% | 998 |
| 全部步 | 0.140625 | 0.7988% | 998 |

当前步与历史状态任一都可复现分叉。历史臂的 KV 与 GDN 同时来自前序候选，尚未单独量化两者的贡献。

## 归约与 MMA 更新对照

对同一实际 Graph 的 Q/K/V 记录 #2、#25、#174、#175，各 16 层。每档 393,216 个 BF16 输出元素。Pinned PyTorch 的 CUTLASS 路径采用 32 × 128 tile，四个 32 列 warp 的局部和依次累加。试验按每 lane 内顺序、quad 两段加法和 warp 顺序复现分母，并单独测试末块 FMA 归一化及 libdevice exp2。 [Pinned PyTorch forward](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L1204) · [CUTLASS SM80 accumulator mapping](https://github.com/NVIDIA/cutlass/blob/main/examples/41_fused_multi_head_attention/gemm/mma_accum_lambda_iterator.h#L42)

| 直接分页变体 | 128 输入不同元素 | 2048 输入不同元素 |
|---|---:|---:|
| 原三段式 | 378 | 1000 |
| 改分母归约 | 380 | 1000 |
| 改末块归一化 | 381 | 1002 |
| 两者合并 | 382 | 1002 |
| 两者合并 + libdevice exp2 | 382 | 1002 |

继续在两者合并的版本上分别将 QK 或 PV 的收缩维按 32 拆分，并验证两者都按 32 或 16 拆分。每一种的输出差异计数与逐样本误差统计均一致。2048 输入里，按 16 拆分的 CUDA Event 中位增加至 16.37 µs，对照无拆分的 14.39 µs。该扫描否定了这些 Triton 收缩分块对所观察差异的影响，具体残差来源仍待拆解。两轮的原始数据及测试脚本见 `ordered.json`、`mma.json`。

## 原生变长对照

四组 Query 合并成 ragged batch 后，通过 ATen 的现有 BF16 CUTLASS 路径读取 GPU 上的有效长度。这样可直接产生模型所需的 query 行次序，并避免计算部分填充 K。真长度版本只剩三处输出差异，均发生在输出 #2，且原固定 bucket 在该步有全掩码尾块。参考 SDPA 的最后一块会执行不同的归一化，直接截到有效长度会改变哪一块负责最后一次累加。 [ATen 接口](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/native_functions.yaml#L13392) · [CUTLASS 末块归一化](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/epilogue/epilogue_rescale_output.h#L135)

修正版保留最后活动块的掩码，并在参考仍有后续全掩码块时保留 8 个对齐的掩码 key，维持末块归一化。首次原型传入的共享 bias 视图跨逻辑 batch 的 stride 错误，导致输出非有限；修复为 batch/query 零 stride 并对齐尾块后通过。对同一份输入，修正版在两档合计 128 个真实样本中全部与参考一致。

| 方案 | 128 输入不同元素 / 单层中位 | 2048 输入不同元素 / 单层中位 |
|---|---:|---:|
| 当前路径 | 0 / 41.00 µs | 0 / 178.30 µs |
| 原生真长度，直接截断 | 1 / 32.80 µs | 2 / 161.86 µs |
| 保留掩码末块 | 0 / 36.88 µs | 0 / 174.19 µs |

单层为 #175 第一层的 10 轮 × 100 次 CUDA Graph Replay，按轮转序计时。真长度版本因逐层差异而停在单层阶段。

## 完整整机对照

128 输入四组 AB/BA 全胜。当前 Mini 的稳态 TPOT 中位为 14.4190 ms，保留掩码末块为 14.2621 ms，配对中位下降 1.04%（0.64%–2.33%）。候选为 70.12 tok/s；相同权重和 prompt 的历史 vLLM 为 78.00 tok/s、SGLang 为 89.75 tok/s。计时仍取 CPU 可见输出 #33 至 #240。短档 39 份诊断 logits 逐位一致，两臂每次 256 个输出均与历史 Mini/vLLM 序列一致。每次 255 Replay、1 Reuse、0 Capture，Eager 只来自 Prefill chunk。

2048 输入 16.6576 → 16.6445 ms，配对中位降幅 0.028%，2/4 更快，降幅范围 −0.19% 到 +0.76%。长档增量不足以支持稳定收益。两档的 78 份完整诊断 logits 逐位一致，每个正式请求的 256 个输出均与历史 Mini/vLLM 一致。

原型跨页回归 2 通过、0 跳过，验证 24/144 块容量、tile 边界、物理页重映射、NaN padding、固定输出地址、正确 K/V 写入及 BF16 位模式一致。VS Code 重连接后取回最终结果。`model_partial.json` 保留了断开前的数据快照。

复现脚本依赖前次归档的 `paged_tiled.py`、`paged_split.py` 与 `raw_decode.py`，以及当前基线的 Shared-W4 loader。原始日志保留了各候选门槛与首次 bias 错误。

## 短 bucket 正式集成

`--varlen-kv` 仅在显式启用、Graph bucket 容量不超过 384 token 时选择变长路径。复用现有 KV gather kernel，由同一 launch 生成 GPU offsets 和有效长度。长档配对的收益不足以支持启用，因此 2048 输入对照使用 Compact KV。

正式定向回归 **13 通过、0 跳过**，覆盖原 Graph Paged、Compact KV，以及新的 BF16 位模式、物理页重映射和 tile 边界对照。固定 128 输入的常规 CLI 完成六次 20-token 请求，全部匹配历史序列，每次 19 Replay，后五次复用 Graph。集成后独立发三次 256-token 请求的中位 TPOT 为短档 **14.2485 ms / 70.18 tok/s**，长档 **16.8120 ms / 59.48 tok/s**。六次请求的全部输出与历史 Mini/vLLM 一致。增量收益引用前节的 AB/BA 配对，外部引擎数据使用同一历史 207-step 窗口。
