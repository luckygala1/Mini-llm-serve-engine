# RTX 5090 · BF16 LM Head 无损指数打包

基线 `7b8f0cc4450c8e608c26372627c2c135186c20e7`，使用公共 Shared-W4 27B AWQ 权重的原始 BF16 LM Head。上轮 [32 步节点时间线](../20261128_decode_gdn_shared_layout/SUMMARY.md)显示长档的 LM Head 单次 1.627 ms，权重字段 99.9764% 的指数落在 109–123。CUDA 实验将符号和尾数保存在 8 位流，常见指数保存在 4 位流，稀有指数经 128 元素组的偏移表读取。每个实际权重均从打包数据还原并比对原始 BF16 位模式。

完整 `248320 × 5120` 矩阵的原始 2,542,796,800 字节减少到 1,984,673,536 字节，实际减少 21.95%，包括偏移表和稀有指数侧数据。测试取短档 128 输入和长档 2048 输入的第 2、3 个输出对应的四份真实 LM Head 激活。五个臂各自 Capture，换输入逐一验证 Replay 结果。计时为 10 轮交替顺序的 CUDA Event，每轮每臂 16 次 Replay。

| 方案 | LM Head 中位 GPU 时间 | 对应原布局配对中位降幅 |
|---|---:|---:|
| PyTorch BF16 Linear | 1.6291 ms | — |
| BF16 4-warp 对照 | 1.4975 ms | — |
| 打包 4-warp | 1.1969 ms | 20.08%，10/10 更快 |
| BF16 8-warp 对照 | 1.4977 ms | — |
| 打包 8-warp | 1.2003 ms | 19.85%，10/10 更快 |

打包与同计算顺序的 BF16 对照在四份输入逐位一致。对 PyTorch，4-warp 候选四份 logits 各有 12–31 个元素不同，最大绝对误差 0.03125，最大相对 L2 为 0.00366%，四份 Top-1 全部相同。与 PyTorch 的 26.53% 单算子降幅同时包含自研几何和压缩布局收益，不能直接用于整机 TPOT。候选和对照均使用原始 BF16 位值及 FP32 累加。编译 40/36 寄存器，两个臂无 spill。

## 27B 稳态 Decode 配对

同一进程只加载一次公共 27B 权重，两个独立 KV/GDN/Graph 池。Prefill 共用原始 PyTorch BF16 Head，候选只在完整模型的单 Token Decode Graph 中执行 4-warp 打包 Head。两个臂持有相同原始权重与额外打包缓冲区，采用相同 GDN 单份布局、短档变长 SDPA 和长档 Compact KV。每档独立跑 255 步逐步 logits 诊断后，各做四组 AB/BA 的 256-token 请求。正式 TPOT 取 CPU 可见输出 #33 到 #240 之间的 207 步，排除 Prefill、Capture、预热和诊断。

| 输入 | PyTorch LM Head TPOT | 打包 TPOT | 配对降幅 | 候选更快 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|---:|
| 128 token | 13.8848 ms | 13.5268 ms | 2.62% | 4/4 | 73.93 / 78.00 / 89.75 tok/s |
| 2048 token | 16.4954 ms | 16.0940 ms | 2.56% | 4/4 | 62.13 / 77.56 / 89.22 tok/s |

- 128 输入的四组 TPOT 降幅为 3.153%、1.952%、3.169%、2.093%。逐步 logits 0/255 完全逐位相同，单步最多 39 个元素不同，最大绝对误差 0.0625，最大相对 L2 0.004649%。相对同权重历史 Mini 累计 TPOT 降幅 17.03%。
- 2048 输入的四组 TPOT 降幅为 2.571%、3.494%、2.123%、2.558%。逐步 logits 0/255 完全逐位相同，单步最多 83 个元素不同，最大绝对误差 0.0625，最大相对 L2 0.004794%。相对同权重历史 Mini 累计 TPOT 降幅 17.41%。

两档 510 份诊断 logits 均有限且 Argmax 完全一致，诊断和 16 次正式请求的 256 个输出全部匹配同权重历史 Mini/vLLM。每个正式请求 255 Replay、1 Reuse、0 Capture，Eager 来自 Prefill。KV/GDN/活跃 Graph 清理通过，INT4 Reference Linear 调用为零。外部引擎列采用同模型、Prompt 与计时窗口的历史实测，SGLang 长档续文从第 21 个输出分叉。

本轮只在实验入口启用。1,984,673,536 字节是打包权重的独立存储，整机配对期间同时保留原始 BF16 权重，故不能用单算子存储降幅代表整机峰值显存。下一轮可让 Prefill 按需读回原 BF16 位模式，常驻仅保留打包权重，分别验证 TTFT、峰值以及长短档稳态 Decode。

复现使用 `probe.py` 记录单算子、生成校验过的扩展。以相同模型、Prompt artifact、历史 `mini.json`、`probe.json`、扩展路径和新输出路径运行 `model_ab.py`。将已归档的 `20261128_raw_decode_baseline` 和仓库 `benchmark/external_engines` 加入 `PYTHONPATH`，并设置 `TORCH_CUDA_ARCH_LIST=12.0`。原始数据保留扩展与 checkpoint 哈希。
