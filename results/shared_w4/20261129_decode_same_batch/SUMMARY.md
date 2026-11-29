# RTX 5090 三引擎同批次稳态 Decode

Mini 正式入口版本 `bb78494f85d3dec3db48b8fa64f334e92254e483`。Mini、vLLM 0.34.0 和 SGLang 0.5.23 在同一台 RTX 5090 上顺序执行。三个进程都校验了同一个公共 Shared-W4 27B AWQ safetensors SHA256、配置 SHA256 和固定输入。两档输入分别为重复的 128-token Prompt 和固定的 2048-token WikiText 片段。单请求、贪心、256 个原始输出 ID，BF16 KV，禁用 prefix cache，按输出 ID 对齐计时。

每引擎每档预热后做三次正式请求。全部比较采用第 33 至第 240 个 CPU 可见输出之间的 207 步。Prefill、Graph Capture、预热和 Profiler 不进入窗口。Mini 的 128 档使用变长 SDPA，2048 档启用四路 V 拆分。Mini 的每次正式请求均 255 Replay、1 Reuse、0 Capture，Eager 仅来自 Prefill，INT4 Reference 为零，KV/GDN 及活跃 Graph 正常释放。

| 输入 | Mini TPOT / tok/s | vLLM TPOT / tok/s | SGLang TPOT / tok/s |
|---|---:|---:|---:|
| 128 token | 12.58082 ms / 79.49 | 12.83799 ms / 77.89 | 11.14231 ms / 89.75 |
| 2048 token | 14.40883 ms / 69.40 | 12.91090 ms / 77.45 | 11.21867 ms / 89.14 |

相对同批次 vLLM，Mini 短档 TPOT 低 2.00%，长档 TPOT 高 11.60%。相对最初 [同权重 Mini](../20261128_raw_decode_baseline/SUMMARY.md)，当前 Mini 短档和长档的 TPOT 累计下降约 22.83% 和 26.06%。各样本范围及 TTFT 记录在 `comparison.json`，原始时间戳保存在各自 engine JSON。

短档的三引擎所有样本均有相同的 256 个输出 token。长档 Mini 与 vLLM 所有样本均完全一致。SGLang 长档第一轮完整匹配 Mini，TPOT 为 11.22027 ms。第二、三轮分别首次在第 142、21 个输出分叉。上表保留 SGLang 的全部三次样本，其长档中位描述相同权重和 Prompt 下的实际运行，完整续文匹配只在其中一次得到验证。

SGLang 的兼容适配将 48 个 g128 的 N=96 GDN Linear 补齐到物理 N=128，验证原权重字节和 scale，运行后切回 N=96，仍使用同一个 checkpoint。长档按既有成功配置保留 32 个额外 context 位置，vLLM 使用原生引擎。vLLM 启动时的 tokenizer 跳过提示保留在日志，原始 token 输入输出成功完成。

`raw_decode.py`、`run_sglang.py` 和 `compare_decode.py` 给出复现及验收入口。三项正式报告都成功结束，本地重算 `comparison.json` 与开发机生成文件逐字相同。常规入口验收另见 [正式接入与 CUDA 测试](../20261129_decode_vsplit_integrated/SUMMARY.md)。

## 四路拆分后的独立 GPU 节点采样

另起一条固定长档请求，只在第 33 个输出之后采集连续 32 次 Replay。256 个输出 ID 与正式 Mini 请求全部一致。每步有 1,753 个 GPU kernel 节点，GPU kernel 首尾跨度中位 14.281 ms，忙时间并集 13.835 ms，内部间隙 0.445 ms。源 SQLite 哈希核对通过，原始 Nsight 文件留在开发机 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-vsplit-final-1/next_profile`。Profiler 下日志的诊断 TPOT 独立于正式结果。

| 算子组 | 每步次数 | 每步 GPU 累计均值 |
|---|---:|---:|
| MLP Gate/Up GEMV | 64 | 3.738 ms |
| MLP Down GEMV | 64 | 2.297 ms |
| 16 层 SDPA | 16 | 1.999 ms |
| GDN QKV/Z GEMV | 48 | 1.441 ms |
| 打包 LM Head GEMV | 1 | 1.190 ms |
| Attention KV Gather | 16 | 0.118 ms |

上一轮的 [打包 LM Head 时间线](../20261128_decode_lmhead_single/nodes.json) 中，SDPA 为 2.732 ms，网格为 1×4×1。本轮 SDPA 均值为 1.999 ms，网格实际变为 1×4×4。两次独立采样的 SDPA GPU 累计时间相差约 0.733 ms。整机收益来自另行执行的配对实验。MLP Gate/Up 与 Down 共约 6.04 ms，是当前最大的算子组。下一轮优先按两种形状定位 GEMV 的剩余成本。
