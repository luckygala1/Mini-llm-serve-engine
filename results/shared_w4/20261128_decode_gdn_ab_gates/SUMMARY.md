# RTX 5090 · GDN A/B 门控融合

基线 `b52940d1b6c7971203b3ce5092aa8ca37791e145`。上一轮节点时间线中，48 次 A/B softplus、48 次 GDN sigmoid 和 48 次 exp 的 GPU 累时分别约 0.047、0.044 和 0.038 ms，另有投影输出转换、加偏置、取负、相乘等零散节点。候选在加载后预计算只读层参数 `-exp(A_log.float())`。单 Token Decode 将既有 A/B GEMV 的 FP32 输出转为 BF16 位值，再走 FP32 sigmoid/softplus 计算和原 BF16 beta 输出。沿用默认 softplus 阈值，融合时保留中间精度。多行 Prefill 和 GDN 循环方程沿用原路径。

整机在一个 27B Shared-W4 进程采用两套 KV/GDN/Graph 池，两个臂都启用 GDN QKV/Z 与 Attention Q/K/V 合并。短档用变长原生 SDPA，长档用 Compact KV，原 BF16 LM Head 相同。每档四组 AB/BA、固定输入 256 个生成 token。正式 TPOT 取 CPU 可见输出 #33–#240 中的 207 步，排除 Prefill、预热、Capture、逐步诊断和 Profiler。

九组实际权重，两份替换输入和一份极值输入，27 组 FP32 衰减和 BF16 beta 均逐位相同。CUDA Event 中位 8.1920 → 1.1378 µs，配对中位降幅 86.111%，12/12 轮更快。微基准只计 A/B 投影完成后的门控计算。

| 输入 | 分开 TPOT | 合并 TPOT | 配对中位降幅 | 合并更快 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|---:|
| 128 token | 13.6552 ms | 13.1909 ms | 3.480% | 4/4 | 75.81 / 78.00 / 89.75 tok/s |
| 2048 token | 16.1732 ms | 15.6951 ms | 2.979% | 4/4 | 63.71 / 77.56 / 89.22 tok/s |

- 128 输入逐对降幅 4.076%、2.608%、3.406%、3.553%。
- 2048 输入逐对降幅 2.827%、3.004%、3.414%、2.954%。

两档各 39 份整机诊断 logits 有限且逐位一致。16 次正式请求各 256 个输出，与同权重历史 Mini/vLLM 匹配。每次 255 Replay、1 Reuse、0 Capture，KV/GDN/活跃 Graph 回收，INT4 Reference 调用为零。外部引擎是同权重、同输入、同窗口的历史对照；SGLang 长档在第 21 个输出分叉。CPU 回归 15 项通过。

CUDA 参考公式见 [ATen sigmoid](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu#L147-L152) 与 [ATen softplus](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/ActivationSoftplusKernel.cu#L29-L36)。复现实验使用本目录的 `candidate.patch` 与 `gdn_ab_gates.py`，将后者放入 `src/mini_llm/ops`，从同权重历史 `mini.json` 传入 Prompt 和基线。依赖仓库 `src`、`benchmark/external_engines` 及 `results/shared_w4/20261128_raw_decode_baseline`。

## 常规入口与节点验证

`--fuse-gdn-ab-gates` 依赖 `--stack-gdn-ab`。常规入口在 RTX 5090 上启用 48 个融合层，六次短档 20-token 请求全部匹配原前缀，每次 19 Replay，后五次复用 Graph。提交源码与真机文件逐字一致。

2048-token 输入，两臂各采 32 次连续 Replay。每步 CUDA kernel 节点 2201 → 1817，减少 384。融合 kernel 每步 48 次，GPU 累计 0.0385 ms。
Profiler 的 GPU kernel 首尾跨度中位 16.0441 → 15.5805 ms。两份采样的完整输出与正式配对相同，Profiler 时延独立于正式配对。原始 Nsight 仍留在开发机，归档存放哈希和派生节点记录。
