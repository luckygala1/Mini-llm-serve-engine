# RTX 5090 · Prefill 和 Decode 共用 GDN INT4 权重

上一轮在 [CUDA Event 微基准及 27B 配对](../20261128_decode_gdn_lane_pack/SUMMARY.md)中验证过 QKV、Z、Out 的 lane 重排，TPOT 配对中位下降 2.08% / 2.02%。原型保留一份原始权重和一份打包权重，新增 2.58 GiB 的 INT4 存储。本轮通过 `--gdn-lane-pack` 加载时转换 144 个投影，Prefill GEMM 按逻辑 K 顺序从打包布局读取，Decode GEMV 沿用前次验证过的代码。磁盘上仍使用同一个公共 AWQ g128 权重。

基线是 `74f545ec4d24d979409aae49de8c709f08f4fb97`。两臂同 RTX 5090 SM120、PyTorch 2.13.0+cu132、BF16 KV、单请求贪心。每臂在各自进程中只加载一次模型，短档使用变长 SDPA，长档使用 Compact KV。各档各跑三次 256-token 请求。TPOT 采用 CPU 可见输出 #33 到 #240 的 207 步，排除 Prefill、Capture、预热和逐步诊断。本轮比较独立复测的中位数，配对收益以原型四组 AB/BA 为依据。

| 输入 | 单份基线 TPOT | 单份候选 TPOT | 中位降幅 | 候选 tok/s | vLLM 0.34.0 | SGLang 0.5.23 | 两臂峰值已分配显存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 token | 14.1690 ms | 13.9487 ms | 1.55% | 71.69 | 78.00 | 89.75 | 17.266 / 17.313 GiB |
| 2048 token | 16.7442 ms | 16.4490 ms | 1.76% | 60.79 | 77.56 | 89.22 | 17.551 / 17.598 GiB |

- 128 输入的三个 TPOT 样本为基线 14.1340, 14.3715, 14.1690 ms，候选 13.8250, 13.9635, 13.9487 ms。TTFT 中位为 753.29 / 739.11 ms。相对同权重历史 Mini，当前 TPOT 累计下降 14.44%。
- 2048 输入的三个 TPOT 样本为基线 16.7442, 16.7658, 16.6820 ms，候选 16.4490, 16.4468, 16.4902 ms。TTFT 中位为 11905.08 / 11945.40 ms。相对同权重历史 Mini，当前 TPOT 累计下降 15.59%。

模型加载后的 PyTorch 已分配显存基线 16.916 GiB，候选 16.962 GiB，实测差 47.53 MiB。两臂 INT4 权重存储同为 12,175,278,080 字节。

两档 17 个 Prefill chunk 的最后位置 logits 与 78 步 Decode logits 均有限，原始字节 SHA256 逐项一致。12 次正式请求的 256 个输出与历史 Mini/vLLM 一致，各有 255 Replay、1 Reuse、0 Capture。Eager 调用来自 Prefill，Reference Linear 调用为零，请求结束后回收 KV/GDN/活跃 Graph。SGLang 短档续文一致，长档于第 21 个输出分叉。外部引擎列来自同权重和同计时口径的历史记录。

两个扩展编译成功。定向 CUDA 测试 5 通过、0 跳过，包含三种 GDN 形状、12 档 Prefill 行数、换输入 Graph Replay、非对称最小值拒绝，以及已有 MLP down 与 gate/up 布局。实际 CLI 输出报告记录 144 个新布局投影，六次 20-token 请求与历史前缀相同，均 19 Replay，其中五次复用 Graph。首次 benchmark runner 重复注册 `--corpus`，在加载模型前退出。修正后重新验证，两个阶段保留在 `run.log` 和 `run-r2.log`。

峰值已分配显存实测差 47.53 MiB。两条路径的逻辑 INT4 权重存储完全相等，原型的 2.58 GiB 重复权重已省去。短档和长档 TTFT 的独立复测也已列出，差异需进一步配对才能判断 Prefill 增量。

复现使用 `gdn_shared_run.py mini --model MODEL --prompt-artifact PROMPT --history ../20261128_raw_decode_baseline/mini.json --output NEW_PATH`，候选加入 `--gdn-lane-pack`。常规入口及构建步骤见 [Shared-W4 README](../../../benchmark/external_engines/README.md)。

## 集成后的长档 GPU 节点

另起独立请求，从第 33 个输出后采集 32 次连续 Decode Replay。完整序列仍与历史 vLLM 一致。每步 2361 个 GPU kernel，kernel 首尾跨度中位 16.342 ms，忙时间并集 15.773 ms，内部间隙 0.569 ms。正式 TPOT 采用无 Profiler 运行。Nsight 采集和导出成功，远端分析步骤发现旧路径没有解析脚本，随后用仓库中已归档的 `analyze_nodes.py` 在本机处理同一份 SQLite。原始 Nsight 报告和 SQLite 留在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-gdn-shared-layout-1`，对应 SHA256 见 `trace.sha256`。

| Kernel 组 | 每步调用数 | 每步 GPU 累计均值 |
|---|---:|---:|
| MLP Gate/Up 相邻行 GEMV | 64 | 3.751 ms |
| Attention SDPA | 16 | 2.683 ms |
| MLP Down GEMV | 64 | 2.369 ms |
| BF16 LM Head | 1 | 1.627 ms |
| GDN QKV lane-pair GEMV | 48 | 0.974 ms |
| GDN Z lane-pair GEMV | 48 | 0.619 ms |
| GDN Out lane-packed GEMV | 48 | 0.606 ms |

## LM Head 无损布局的前置测量

直接扫描同权重 safetensors 中 `lm_head.weight` 的 1,271,398,400 个 BF16 元素。原始存储 2,542,796,800 字节。前 15 种指数覆盖 99.9764%，前 7 种覆盖 97.0255%。为保持精确 BF16 位模式，保留符号和尾数，并为其余指数保留逃逸编码。4 位索引模型的理想载荷为 12.0019 bits/weight，约比 16 位原始布局少 24.99%。该估算未包含布局元数据、地址对齐和 GPU 解码成本。每 128 个连续 K 权重为一组时，99.2969% 的组可用同组基准加 4 位指数差表示，剩余组需保留原值或走精确逃逸路径。完整指数直方图和分组统计见 `head_distribution.json`。

下一轮先用实际 LM Head 输入对照原 BF16 GEMV，验证解包逐位一致、候选 logits 和 Argmax，以及 CUDA Graph Replay 时间。仅在 GPU 微基准有收益时进入 256-token 整机配对。
