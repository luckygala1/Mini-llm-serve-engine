# RTX 5090 · 短 Prefill 数值验证、GDN 分块和 vLLM 同权重对照

基础源码为 `7b8caa8bac87900be976597f819e63644a2e85b2`。同一台 RTX 5090，同一公共 27B AWQ 权重、配置和 Token Rush 语料。哈希及 496 个 INT4 模块加载计数见 `manifest.json` 与 `teacher.json`。Mini 使用 PyTorch 2.13.0+cu132。

## MLP Tensor Core 数值检查

WikiText-2、code、math 各取每档 12 个不重叠窗口。每个窗口完整来自原始语料的一行，Prefill 后 20 个真实 token 作为两臂的共同续文。两臂交替执行，使用 Eager Decode 以固定上下文。72 个窗口、144 次完整请求全部结束，所有 logits 有限，反馈 Token 和资源回收均核对。

| 输入 | 对照步数 | 平均真实续文 NLL 差 | 按窗口 bootstrap 95% 区间 | 平均 KL | Argmax 一致 | 最大相对 L2 |
|---|---:|---:|---:|---:|---:|---:|
| 49 Token | 720 | −0.001164 | [−0.004579, +0.002154] | 0.000841 | 710/720 | 11.46% |
| 97 Token | 720 | +0.000921 | [−0.001050, +0.002851] | 0.000674 | 710/720 | 26.26% |

NLL 和 KL 单位为 nats。重采样区间反映本批窗口的波动，不能据此建立总体质量等价。两档都存在 argmax 分歧，保留为实验路径。按语料的数值和极值见 `quality_summary.json`，`python summarize.py` 可重算。

## 启用 MLP 候选后的 GPU 热点

Nsight Systems 只捕获两个已预热的 Prefill。Kernel 以 CUDA launch correlation 关联至 NVTX 投影，两个输入均覆盖 497 个投影。每档共 4,877 个实际 GPU kernel。合计 kernel 时间与时间并集在这两条 trace 上相同。

| 输入 | GPU kernel 时间并集 | MLP gate/up/down | GDN QKV | GDN z | GDN out | GDN 三项合计占比 |
|---|---:|---:|---:|---:|---:|---:|
| 49 Token | 226.62 ms | 45.48 ms | 38.30 ms | 32.59 ms | 30.13 ms | 44.6% |
| 97 Token | 321.65 ms | 55.09 ms | 70.40 ms | 53.94 ms | 45.27 ms | 52.7% |

原始 Nsight 文件保留于远端 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/prefill-short-residual`。档内有 SHA256、逐 kernel JSON、按投影统计和日志。用上一轮的 `analyze.py` 可从当前 SQLite 与 manifest 重算。

## 保持数值的 GDN 分块

四份真实权重、六种顺序，对每种长度和角色逐核验证 BN32、BM32、BM64 输出相同且有限。保留 Z 的 BM32 候选（49/97 行分别降低 8.91%/4.65%，均为 6/6），以及 97 行的 QKV、输出 BM64 候选（分别降低 7.78% 和 5.18%，均为 6/6）。49 行 QKV 的 0.39% 差异不支持更换，输出 BM64 退化 14.20%。

整机从同一 MLP Tensor Core 实验路径开始，使用同权重、同 Prompt、同 Runner 和单槽 Graph 复用。两档各 8 对正式请求。40 份诊断 logits 有限且逐位一致，生成序列一致。各 GDN 投影在每次 Prefill 执行一次，正式请求均为 0 Capture、1 Reuse、19 Replay、1 次 Prefill Eager，零 INT4 Reference，KV/GDN 正常回收。

| 输入 | TTFT 中位，旧 → 新 | TTFT 配对降幅 | 请求中位，旧 → 新 | 请求配对降幅 |
|---|---:|---:|---:|---:|
| 49 Token | 236.22 → 235.19 ms | 1.08%（6/8） | 542.82 → 541.34 ms | 0.50%（6/8） |
| 97 Token | 331.62 → 314.18 ms | 5.27%（8/8） | 639.34 → 621.57 ms | 2.78%（8/8） |

97 行结果稳定。49 行请求收益较小，个别配对反向。验证只覆盖两个长度，路由改动仅存在于实验脚本。

## 与 vLLM 的同权重对照

vLLM 0.34.0 使用自己的 Marlin 路径，单请求、BF16、关闭前缀缓存和 detokenize，20 greedy 输出。禁用 tokenizer 后文本聊天模板预热出现警告，Token ID API 的实际预热及正式请求均完成。每档一次预热和六次正式样本。所有正式输出与 Mini 这两个 Prompt 的 20 个 ID 完全一致。完整请求统计均取 CPU 可见 Token ID 边界，Mini 与 vLLM 来自各自串行运行的样本，跨引擎比值基于中位数。

| 输入 | Mini，上一轮 MLP 实验 | Mini，加 GDN 分块 | vLLM | 最新 Mini / vLLM |
|---|---:|---:|---:|---:|
| 49 Token | 542.56 ms | 541.34 ms | 343.24 ms | 1.58× |
| 97 Token | 638.83 ms | 621.57 ms | 341.76 ms | 1.82× |

SGLang 仍缺同权重有效样本，其已记录的原生 Marlin 重排错误是 N=96 无法被 tile N=64 整除。下一轮先确定 GDN 分块在相邻行数的收益边界，再验证可保持原矩阵和输出形状的 SGLang 加载路径。
