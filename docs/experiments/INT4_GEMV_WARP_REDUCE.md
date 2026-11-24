# INT4 GEMV：先做 warp 内归约的候选

状态：候选实现与离线检查完成，CUDA 编译、GPU 正确性和性能数据待上机填写。
本文件不宣称加速。代码基于 Mini Engine `4960686927b23476ddc6c5b16d24e1bf1d4507b8`。

## 1. 问题、假设和改动范围

现有 Decode 分析已经把 INT4 GEMV 列为主要耗时来源，详见
[Step 16 分析](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/SUMMARY.md)。
这能确定优先优化哪个算子，尚不能证明 shared memory 或 barrier 是该算子的主要瓶颈。

基线一个 block 计算一行，256 个线程先写 256 个 shared float，再逐轮合并到 32 个，
最后由第一个 warp shuffle 求和。候选改成：8 个 warp 各自先 shuffle，8 个 lane 0
把部分和写到 shared memory；一次 block barrier 后，第一个 warp 再求和。

| 项目 | baseline | warp_reduce |
| --- | --- | --- |
| 每 block 线程数 / 输出行数 | 256 / 1 | 256 / 1 |
| 动态 shared memory | 1024 bytes | 32 bytes |
| 源码中每 block 执行的 barrier | 4 | 1 |
| 最后求和方式 | 共享内存树形归约 + 一个 warp shuffle | 8 个 warp shuffle + 一个 warp shuffle |
| Weight / Scale / Min / X | UINT4 packed / BF16 / BF16 / BF16 | 相同 |
| 累加与 kernel 输出 | FP32 | FP32 |

基线最后一个 barrier 在当前依赖关系下可省，是否仍存在于机器码以 SASS 为准。
这里的假设是：减少共享内存往返和 block 同步的收益可以抵消新增 shuffle 工作。
实际收益需同机 A/B 与 NCU 验证，不能从 barrier 数量推导加速比。
FP32 求和顺序改变，正确性采用容差而非要求所有随机输出逐 bit 相同。

保留现有 INT4 解包、Scale/Min 映射、逐线程累加循环、256 线程配置、输入检查、
FP32 返回值、current CUDA stream 与 CUDAGuard。本轮未混入向量化、g128 特化或新 weight layout。

## 2. 文件和调用关系

| 文件 | 作用 |
| --- | --- |
| `csrc/adasprint/int4_gemv.cu` | 原始基线，文件和 manifest 哈希保持不变 |
| `csrc/optimized/int4_gemv_warp_reduce.cu` | 独立归约候选，顶部保留派生来源 |
| `setup_int4.py` | 构建两个 GEMV；默认完整构建也保留两种 GEMM |
| `src/mini_llm/ops/int4_linear.py` | 显式 `gemv_backend` 选择，默认 `baseline` |
| `src/mini_llm/models/qwen3_5/loader.py` | 将选择传给加载的 INT4 Linear，并写入 load report |
| `src/mini_llm/engine/hybrid_factory.py` | 分配模型前检查所选扩展，记录 capabilities |
| `benchmark/benchmark_int4_gemv.py` | 不加载模型的两形状单算子配对 A/B 与独立 profile 模式 |
| `tests/integration_m1m2/test_cuda_int4_gemv_warp_reduce.py` | 短 K、奇数边界、非默认 stream 与 Graph Replay 检查 |

单 token 路径：CLI `--gemv-backend warp_reduce` → factory → loader →
`Int4Linear.gemv_backend` → `extension("gemv_warp_reduce")` →
`_int4_gemv_warp_reduce.int4_gemv_warp_reduce()` → `int4_gemv_warp_reduce_kernel`。
多 token 路径仍由 `gemm_backend` 选择。

Graph 在 capture 时记录所选 kernel，必须在创建和捕获 session 前选定后端。
改变 Python 属性不会替换已经捕获的 kernel；切换版本需要释放旧 session 并重新 capture。

## 3. 上机第一轮：只编译、做定向检查、测两形状

获取本轮代码后，在实验 GPU 上执行。先检查资源；存在其他人的计算任务时不要启动竞争实验，
不要终止其他进程。以下路径沿用已验收云端环境，编译目标由当前可见 GPU 和已安装工具链决定。

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
git status -sb
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
MAX_JOBS=4 python setup_int4.py --gemv-only build_ext --inplace
python -m pytest -q tests/integration_m1m2/test_cuda_int4_gemv_warp_reduce.py
```

GPU 检查需要实际执行通过；CPU 的 skipped 不能记为 CUDA 验收成功。
`--gemv-only` 构建 `_int4_gemv` 和 `_int4_gemv_warp_reduce`，不用重新构建 GEMM。
若要运行整模型且 GEMM 扩展尚未安装，使用原完整构建命令
`MAX_JOBS=4 python setup_int4.py build_ext --inplace`。

正式单算子 A/B：

```bash
python benchmark/benchmark_int4_gemv.py \
  --mode benchmark --case all --backend both --weight-copies 4 \
  --output results/int4_gemv_warp_reduce/benchmark.json
```

只测以下两种生产形状，`N` 表示输出维度，对应当前 `.cu` 参数 `M`：

| Case | N | K | 对应模块 |
| --- | ---: | ---: | --- |
| gate_up | 17408 | 5120 | MLP gate/up |
| down | 5120 | 17408 | MLP down |

数据为固定 seed 的 synthetic shape-matched tensors，不是实际 checkpoint 权重。
默认 4 份数值相同但地址独立的 packed weights 和 Scale/Min，图内轮换访问，baseline 与
candidate 共用同一组输入；每份逻辑权重与参数约 45.16 MiB，总计约 180.63 MiB。
这扩大了工作集，但不保证每次 DRAM miss，也不能等同于完整 27B 模型的内存行为。
需要研究缓存敏感性时，才补充 `--weight-copies 1`，并写到另一个 output 文件。

计时使用 CUDA Event 和固定地址 CUDA Graph，记录每次 GEMV 的均摊时间。
预热、capture、数值核对和 Python 输出都在正式计时之外，AB/BA 交替顺序；报告保存每轮数据、
配对比值、设备、软件、源码哈希与工作集。报告中的配对比值大于 1 才表示该试验中候选更快。
不要把均摊 graph 时间称作独立 Eager launch 延迟或完整模型 TPOT。

## 4. NCU：与正式 Benchmark 分开

先取 `gate_up` 的 baseline / candidate 各一次。下面的 `--warmup 0` 只用于便于精确选择
单次 profile launch；NCU 指标用于解释硬件行为，不作为无干扰延迟结果。
两个版本使用完全相同的 NCU 参数和缓存控制。

```bash
mkdir -p results/int4_gemv_warp_reduce
ncu --kernel-name-base function --kernel-name int4_gemv_kernel \
  --launch-count 1 --cache-control all \
  --section LaunchStats --section Occupancy --section WarpStateStats \
  --section MemoryWorkloadAnalysis --section SpeedOfLight \
  --log-file results/int4_gemv_warp_reduce/ncu_gate_up_baseline.txt \
  python benchmark/benchmark_int4_gemv.py \
  --mode profile --case gate_up --backend baseline --warmup 0 --weight-copies 4 \
  --output results/int4_gemv_warp_reduce/profile_gate_up_baseline.json

ncu --kernel-name-base function --kernel-name int4_gemv_warp_reduce_kernel \
  --launch-count 1 --cache-control all \
  --section LaunchStats --section Occupancy --section WarpStateStats \
  --section MemoryWorkloadAnalysis --section SpeedOfLight \
  --log-file results/int4_gemv_warp_reduce/ncu_gate_up_warp_reduce.txt \
  python benchmark/benchmark_int4_gemv.py \
  --mode profile --case gate_up --backend warp_reduce --warmup 0 --weight-copies 4 \
  --output results/int4_gemv_warp_reduce/profile_gate_up_warp_reduce.json
```

CLI 选项见 [NVIDIA Nsight Compute 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。
重点检查寄存器数、实际 shared memory、理论/实际 occupancy、barrier/scoreboard stall、
DRAM/L2 流量与吞吐。若 baseline 中 barrier 等待本来很小，归约候选也可能没有明显收益。
需要解释 `down` 的不同行为时再补该形状，避免无目的扩大 profiling 矩阵。
只归档文本与 JSON；`.so/.o/.ncu-rep/.nsys-rep/.sqlite` 留在本地。

## 5. GPU 结果和完整模型接入

| 检查 | 当前状态 |
| --- | --- |
| 原始三份 CUDA 文件与 manifest 一致 | 离线核对通过 |
| adapter / loader CPU 测试 | 15 passed；不代表 GPU 正确性 |
| CUDA 编译与 3 项定向 GPU 检查 | 待执行；本地无 CUDA，3 项 skipped |
| 两形状单算子 A/B | 待执行，无加速数字 |
| NCU / SASS | 待执行 |
| 完整模型质量与端到端收益 | 待单算子结果支持后执行 |

当前全模型入口已经能显式选择候选：`run_hybrid.py --gemv-backend warp_reduce`。
先通过单算子验收，再用既有 model/checkpoint/prompt 参数做短 smoke。
`run_decode_window_benchmark.py` 也接受相同选项，但它仍比较 W=1 与 W>1，
同一进程中的两个窗口尺寸使用同一个 GEMV 后端；不能把窗口比值当作 kernel 版本的收益。
本轮不自动重新加载 27B，不改变默认后端。若单算子没有稳定收益，就保留实验记录并分析 NCU，
不把候选强行升为默认实现。
