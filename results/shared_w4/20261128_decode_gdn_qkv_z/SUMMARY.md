# GDN QKV/Z 共用输入投影

基线 `894268c08f42b99997373d7592bb123c153bf781`。在 Shared-W4 27B 路径上，每个 GDN 层的 QKV 和 Z 分别是 10240×5120、6144×5120，两者已采用相同的 lane-pair 布局和 g128 对称 BF16 参数。合并沿输出行进行，保留每对行的内部布局和逐行累加次序。Decode 一次调用已有 GEMV，BF16 转换后按原尺寸拆分。Prefill 保留原 GEMM 分流，两条投影分别以同一个打包存储中的视图读取。常规入口通过可选开关启用。

根据已归档的 [长档节点时间线](../20261128_decode_gdn_shared_layout/SUMMARY.md)，两类 GEMV 分别每步执行 48 次，累计占 0.974 ms 和 0.619 ms。合并预计每步少 48 个 GEMV 启动及 48 个 BF16 转换启动。两类矩阵仍须读取全部权重，实际时延取决于调度和缓存行为。

## 验证

- 3 项本地地址对照通过，覆盖 QKV/Z 拼接边界、两个原 CUDA kernel 使用的 lane-pair 偏移和 Z 视图的逻辑 K 顺序。
- Python 语法、隔离补丁应用检查及 `git diff --check` 通过。
- RTX 5090 验收通过，数据见下文。

`run.py` 在一个模型内让两臂使用完全相同的主存储和 INT4 扩展。微基准用 9 组实际权重、两次改变输入的 Capture/Replay 对照，分别验证 FP32 与 BF16 位模式。随后在固定 128/2048 两档分别比较连续 logits，并做四组 256-token AB/BA。稳态 TPOT 窗口沿用 CPU 可见输出 #33 到 #240。两臂使用原 BF16 LM Head、短档变长 SDPA、长档 Compact KV。

## 复现

在独立 GPU 工作区应用 `candidate.patch`。使用已有 Shared-W4 CUDA 扩展和 PyTorch 环境，将该工作区的 `src`、`benchmark/external_engines` 及 `results/shared_w4/20261128_raw_decode_baseline` 放入 `PYTHONPATH`。用 `run.py --model MODEL --prompt-artifact PROMPT --baseline ORIGINAL_MINI_JSON --output NEW_JSON` 启动。验收记录包含原始微基准、两种 Capture、逐步数值及原始 TPOT 样本。

## CPU 路由与存储验证

用已有本机 PyTorch 2.14.0 在独立源码副本应用候选补丁。定向用例运行实际的 GDN buffer 准备和 forward 分流，使用替身实现 CUDA 投影、卷积与状态计算。合并后两条投影仍读取原字节，持有同一主存储的正确偏移。单行路径调用一次 16384 行投影，多行路径保持两次；测试输出和状态更新一致。定向用例 2 通过，现有 INT4 测试 11 通过。实机 CUDA 精度和 TPOT 见下文。

应用补丁后可用 `PYTHONPATH=src python -m pytest -q results/shared_w4/20261128_decode_gdn_qkv_z/test_qkv_z_cpu.py tests/integration_m1m2/test_int4.py` 复现。

`run_on_5090.sh` 可从正常仓库启动同一验收。它检查 GPU 空闲，取固定 Git 快照应用候选，复用指定目录中的扩展并记录二进制哈希。结果写入新目录，主工作树无需应用补丁。参数依次是 Python 可执行文件、已编译的 `mini_llm/ops` 目录、模型目录、Prompt artifact 和新运行目录。本机已通过 Shell 语法、参数校验、隔离启动及模拟 GPU 占用拒绝测试。真实 RTX 5090 测量见下文。

## RTX 5090 验收

同一个 RTX 5090 和同一进程，完整 Shared-W4 27B 模型装载一次。Streaming 输入、权重、注意力、原始 BF16 LM Head 和计算设置相同，两个 Graph 臂仅切换单行 QKV/Z 分流。两臂分别保留独立的 KV/GDN/Graph 池，并共用一份投影权重。正式计时为 CPU 可见输出 #33–#240，各档四组 256-token AB/BA，排除 Prefill、Capture、预热和逐步诊断。

九组实际权重、两次更换输入，18 组 FP32 和 BF16 位模式均相同。CUDA Event 中位 31.9526 → 29.7908 µs，配对中位降幅 6.793%，12/12 轮更快。微基准只测原始 FP32 投影。

| 输入 | 分开 TPOT | 合并 TPOT | 配对中位降幅 | 合并更快 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|---:|
| 128 token | 13.9465 ms | 13.7626 ms | 1.318% | 4/4 | 72.66 / 78.00 / 89.75 tok/s |
| 2048 token | 16.4849 ms | 16.3026 ms | 1.052% | 4/4 | 61.34 / 77.56 / 89.22 tok/s |

- 128 输入逐对降幅 1.333%、2.417%、1.303%、0.536%。
- 2048 输入逐对降幅 1.051%、1.159%、1.031%、1.053%。

48 个 GDN 层验证打包字节与原来一致，拆分投影均是同一连续存储的视图。78 份整机诊断 logits 全部有限且与分开投影逐位一致。两档 16 次正式请求各 256 个输出，与同权重历史 Mini/vLLM 序列匹配。每次 255 Replay、1 Reuse、0 Capture，回收 KV/GDN/活跃 Graph，INT4 Reference 调用为零。外部引擎为历史同权重同窗口对照；SGLang 长档从第 21 个输出开始分叉。LM Head 打包和 Flash Split-K 使用独立实验结果。

## GPU 节点与常规入口

两次独立上机采样均只采集长档稳态 32 次连续 Replay，并核对 256 个输出与 A/B 序列相同。实际 GPU kernel 节点从 2361 降到 2265。48 次 10240 行 QKV GEMV 和 48 次 6144 行 Z GEMV 合并为 48 次 16384 行 GEMV，累计时间由 1.5970 ms 降为 1.4694 ms；BF16 转换一起减少 48 次。GPU kernel 首尾跨度中位为 16.3399 → 16.1539 ms。Profiler 时延独立于正式配对。原始时间线保留于开发机本轮独立目录，SHA256 和逐节点派生统计已归档。

常规命令可通过 `--stack-gdn-qkv-z` 在 `--gdn-lane-pack` 上启用该路径。实际 5090 加载 48 组堆叠投影，六次 20-token 请求均与历史前缀匹配，各 19 Replay，后五次复用 Graph。隔离 CPU 回归复跑 13 项通过。原始独立实验仍可通过本目录脚本复现。
