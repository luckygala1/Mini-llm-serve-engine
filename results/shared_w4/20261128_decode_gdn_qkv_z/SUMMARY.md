# GDN QKV/Z 共用输入投影

基线 `894268c08f42b99997373d7592bb123c153bf781`。在 Shared-W4 27B 路径上，每个 GDN 层的 QKV 和 Z 分别是 10240×5120、6144×5120，两者已采用相同的 lane-pair 布局和 g128 对称 BF16 参数。合并沿输出行进行，保留每对行的内部布局和逐行累加次序。Decode 一次调用已有 GEMV，BF16 转换后按原尺寸拆分。Prefill 保留原 GEMM 分流，两条投影分别以同一个打包存储中的视图读取。候选补丁未接入主执行路径。

根据已归档的 [长档节点时间线](../20261128_decode_gdn_shared_layout/SUMMARY.md)，两类 GEMV 分别每步执行 48 次，累计占 0.974 ms 和 0.619 ms。合并预计每步少 48 个 GEMV 启动及 48 个 BF16 转换启动。两类矩阵仍须读取全部权重，实际时延取决于调度和缓存行为。

## 验证

- 3 项本地地址对照通过，覆盖 QKV/Z 拼接边界、两个原 CUDA kernel 使用的 lane-pair 偏移和 Z 视图的逻辑 K 顺序。
- Python 语法、隔离补丁应用检查及 `git diff --check` 通过。
- GPU 待运行。远端只读隧道可用，VS Code 窗口输入暂不可用。

`run.py` 在一个模型内让两臂使用完全相同的主存储和 INT4 扩展。微基准用 9 组实际权重、两次改变输入的 Capture/Replay 对照，分别验证 FP32 与 BF16 位模式。随后在固定 128/2048 两档分别比较连续 logits，并做四组 256-token AB/BA。稳态 TPOT 窗口沿用 CPU 可见输出 #33 到 #240。两臂使用原 BF16 LM Head、短档变长 SDPA、长档 Compact KV。

## 复现

在独立 GPU 工作区应用 `candidate.patch`。使用已有 Shared-W4 CUDA 扩展和 PyTorch 环境，将该工作区的 `src`、`benchmark/external_engines` 及 `results/shared_w4/20261128_raw_decode_baseline` 放入 `PYTHONPATH`。用 `run.py --model MODEL --prompt-artifact PROMPT --baseline ORIGINAL_MINI_JSON --output NEW_JSON` 启动。验收记录包含原始微基准、两种 Capture、逐步数值及原始 TPOT 样本。

## CPU 路由与存储验证

用已有本机 PyTorch 2.14.0 在独立源码副本应用候选补丁。定向用例运行实际的 GDN buffer 准备和 forward 分流，使用替身实现 CUDA 投影、卷积与状态计算。合并后两条投影仍读取原字节，持有同一主存储的正确偏移。单行路径调用一次 16384 行投影，多行路径保持两次；测试输出和状态更新一致。定向用例 2 通过，现有 INT4 测试 11 通过。实机 CUDA 精度和 TPOT 待验证。

应用补丁后可用 `PYTHONPATH=src python -m pytest -q results/shared_w4/20261128_decode_gdn_qkv_z/test_qkv_z_cpu.py tests/integration_m1m2/test_int4.py` 复现。

`run_on_5090.sh` 可从正常仓库启动同一验收。它检查 GPU 空闲，取固定 Git 快照应用候选，复用指定目录中的扩展并记录二进制哈希。结果写入新目录，主工作树无需应用补丁。参数依次是 Python 可执行文件、已编译的 `mini_llm/ops` 目录、模型目录、Prompt artifact 和新运行目录。本机已通过 Shell 语法、参数校验、隔离启动及模拟 GPU 占用拒绝测试。真实 RTX 5090 测量仍待运行。
