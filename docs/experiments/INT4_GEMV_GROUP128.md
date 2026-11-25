# INT4 GEMV：g128 组内计算候选

状态：当前源码改为每线程合并四个元素、全部组结束后再做 Warp 归约；本次调整的
CUDA 编译、GPU 正确性和性能结果待上机归档。开发环境没有 CUDA GPU / NVCC。
首版已经完成 GPU 验收，但它的性能结果不能当作本次调整后的结果。

| 版本 | 系数应用与归约位置 | 验证状态 |
| --- | --- | --- |
| 首版，源码提交 `b8b7b0d` | 每组先归约两个和，再由 lane 0 应用 Scale/Min | RTX 5090：5 项 CUDA 检查通过；Gate/Up 延迟降低 2.411%，Down 增加 4.404% |
| 当前线程内四元素版本 | 每个 lane 先应用本组 Scale/Min，所有组结束后归约 `acc` | 待重新构建和 GPU 验收 |

首版原始报告保留在
[`results/int4_gemv_group128/20261125_083207`](../../results/int4_gemv_group128/20261125_083207/SUMMARY.md)。
沿用 `group128` 入口，使用源码提交、二进制 SHA 和扩展导出的实现标记区分版本；不覆盖旧报告。

## 1. 本轮改变什么

当前量化格式为 `w = q * scale + min`，每行每 128 个权重共享一对 BF16 Scale/Min。
当前候选在每个线程内，对它负责的同组四个元素计算：

```text
lane_acc += scale_g * sum_lane4(q * x) + min_g * sum_lane4(x)
# 所有组结束后：
warp_result = sum_lanes(lane_acc)
y[row] = sum_warps(warp_result)
```

`x[j]` 仍然逐元素读取；Scale/Min 在当前组内对每个 lane 的四元素局部和应用一次。
相较首版，去掉了组循环内的两次 Warp 归约，并让所有 lane 累加自己的 `acc`。
相较 `warp_reduce`，仍保留同组四个元素的局部代数合并和新的读取分工。
Scale/Min 从只有 lane 0 使用变成所有 lane 使用，实际取舍需要测量，不能仅由 Shuffle 次数承诺加速。
代数等价不保证 FP32 逐 bit 相同，已有 Benchmark 会记录误差并执行数值检查。

| 层级 | 分工 |
| --- | --- |
| Block | 一行输出，256 个线程，即 8 个 Warp |
| Warp | 处理 `warp_id, warp_id+8, ...` 这些量化组 |
| Lane | 两轮各读取一个 Packed Byte，共四个权重 |
| 组内读取 | `byte_idx = group_idx * 64 + part * 32 + lane`；`j = 2 * byte_idx` |
| 每个 Lane | 对自己的四元素局部和应用当前组的 Scale/Min，跨组累加 `acc` |
| Warp 最终归约 | 全部组处理完后归约一次；lane 0 写入该 Warp 的部分和，闲置 Warp 写零 |
| Block 最终归约 | 8 个部分和写入后执行一次 Block 同步，由首 Warp 合并 |

输入沿用 `UINT8 Wq[M,K/2]`、`BF16 scales/mins[M,K/128]` 和 `BF16 x[K]`，返回 `FP32 y[M]`。
这个候选只接受 `group_size=128`、正整数 `K` 且 `K % 128 == 0`；不支持的输入明确报错。
Host wrapper 检查 dtype、形状、连续布局与设备一致性，使用 CUDAGuard 和当前 CUDA Stream。

## 2. 代码入口与比较对象

| 文件 / 参数 | 作用 |
| --- | --- |
| `csrc/optimized/int4_gemv_group128.cu` | 完整候选 Kernel 与 PyTorch Extension wrapper |
| `extension("gemv_group128")` | 调用 `_int4_gemv_group128.int4_gemv_group128()` |
| `setup_int4.py --group128-only` | 只构建新候选；已有有效 `warp_reduce` 构建时使用 |
| `setup_int4.py --gemv-only` | 构建 baseline、warp_reduce、group128 三个 GEMV |
| `tests/integration_m1m2/test_cuda_int4_gemv_group128.py` | 新映射的短 K、多组、Stream / Graph 和输入范围检查 |
| `--backend group128_ab` | `warp_reduce` 与 `group128`，原生 FP32 输出 |
| `--backend group128_reference` | `warp_reduce`、`group128` 与固定 Token Rush Triton 参考，BF16 输出 |

候选只注册扩展与 Benchmark 入口，尚未成为 `Int4Linear` 的模型后端选项。现有生产默认与
`both`、`reference`、`all` 等历史 Benchmark 选择保留原有含义。

新 A/B 和三方比较默认使用 9 份权重、36 次图内调用。三方比较中的 CUDA FP32→BF16 转换
包含在图内计时；FP32 A/B 与 BF16 三方比较分别保存结果。

当前扩展导出 `implementation="thread_fold4_final_warp_reduce"`。Benchmark 从实际导入的
`.so` 读取这个属性，并写入 `extension_artifacts.group128.implementation`；旧二进制缺少
标记时明确报错并要求重新构建，不能只凭新版 Python 脚本就把旧 Kernel 标成新版。

## 3. 一次最小 GPU 会话

以下命令使用既有云端路径，按顺序在同一个 Bash 会话执行。先确认在 `main` 且跟踪文件没有
未提交修改，再快进更新。检查失败时保留现场，不清理用户修改、不强制重置分支。

```bash
set -euo pipefail
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
git status -sb
test "$(git branch --show-current)" = main
git diff --quiet
git diff --cached --quiet
git pull --ff-only origin main
nvidia-smi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    printf '%s\n' 'GPU 上存在计算进程，停止本轮实验并保留其他任务。'
    exit 1
fi

group128_run_dir="results/int4_gemv_group128/$(date -u +%Y%m%d_%H%M%S)_thread_fold4"
mkdir -p "$group128_run_dir"
git rev-parse HEAD | tee "$group128_run_dir/commit.txt"
nvidia-smi | tee "$group128_run_dir/nvidia_smi.txt"
nvcc --version | tee "$group128_run_dir/nvcc.txt"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())" \
  | tee "$group128_run_dir/environment.txt"
```

有可用的旧 `warp_reduce` 扩展就只编译新候选；旧扩展无法导入时使用 GEMV 专项构建。
本次 `group128` 源码已变化，即使旧扩展能导入也必须重新构建。本轮不需要构建 GEMM 或加载模型。

```bash
if PYTHONPATH=src python -c "from mini_llm.ops.int4_linear import extension; extension('gemv_warp_reduce')" \
  > "$group128_run_dir/existing_warp_reduce.txt" 2>&1; then
    group128_build_scope=--group128-only
else
    group128_build_scope=--gemv-only
fi
MAX_JOBS=4 python setup_int4.py "$group128_build_scope" build_ext --inplace \
  2>&1 | tee "$group128_run_dir/build.log"
python -m pytest -q tests/integration_m1m2/test_cuda_int4_gemv_group128.py \
  2>&1 | tee "$group128_run_dir/tests.log"
```

GPU 测试应实际执行通过，不能把全 skipped 当作通过。检查覆盖 `K=128` 时的闲置 Warp、
`K=1152` 时九个组的不均匀分配、真实 `K=5120` 的多轮组累加，以及非默认 Stream 上两组
输入的 Graph Replay。一般随机输入的误差由随后 Benchmark 的 FP64 参考与全行 A/B 检查。

正式 A/B 只运行两个 MLP 形状：

```bash
python benchmark/benchmark_int4_gemv.py \
  --mode benchmark --case all --backend group128_ab \
  --output-contract fp32 \
  --weight-copies 9 --graph-calls 36 --replays 8 --pairs 5 \
  --output "$group128_run_dir/benchmark_fp32.json" \
  2>&1 | tee "$group128_run_dir/benchmark_fp32.log"
```

若编译、测试或 Benchmark 数值检查失败，保留日志和错误报告，先定位失败原因；不要通过
放宽容差让结果变绿。`set -o pipefail` 保证 `tee` 不会掩盖前面命令的失败。

## 4. 可选：同一会话对齐 Token Rush 参考

需要定位与参考实现的差距时再执行以下两条命令。准备工具固定并校验上游源码；参考版本、
适配范围与 SHA256 见 [参考说明](INT4_GEMV_REFERENCE.md)。第一次运行会在计时前完成
Triton JIT/Autotune，不需要重新加载完整模型。

```bash
python tools/prepare_tokenrush_reference.py \
  2>&1 | tee "$group128_run_dir/prepare_reference.log"
python benchmark/benchmark_int4_gemv.py \
  --mode benchmark --case all --backend group128_reference \
  --output-contract bf16 \
  --weight-copies 9 --graph-calls 36 --replays 8 --pairs 5 \
  --output "$group128_run_dir/benchmark_bf16_reference.json" \
  2>&1 | tee "$group128_run_dir/benchmark_bf16_reference.log"
```

## 5. 如何记录和判断结果

| Case | M（Benchmark 中记为 N） | K | 含义 |
| --- | ---: | ---: | --- |
| `gate_up` | 17408 | 5120 | 单个 gate 或 up 投影，未融合成 34816 行 |
| `down` | 5120 | 17408 | MLP down 投影 |

两种形状的每份 Packed Weight + Scale/Min 均为 `47,349,760` bytes；9 份总计
`426,147,840` bytes，即 `406.40625 MiB`。后端共享同一批 synthetic 输入与权重副本，
并按相同顺序轮换地址。它扩大工作集，但不能保证每次都从 DRAM 读取。

正式时间是 CUDA Events 测得的 Graph Replay 设备时间除以 GEMV 调用数，包含必需的输出
转换和节点间隙。数据创建、正确性检查、预热、Capture 与 D2H 输出在计时之外。
它不是完整模型 TPOT，也不是 Nsight 单 Kernel 时长。

阅读 `benchmark_fp32.json` 中的：

- `passed` 和 `cases[].correctness`：先确认数值检查通过。
- `cases[].trials`：保留每轮两种后端的实际时间和执行顺序。
- `cases[].paired_comparisons.warp_reduce_over_group128`：比值是旧候选时间除以新候选时间；
  大于 1 表示本轮新候选更快，延迟降低比例为 `1 - 1 / ratio`。
- `summary`、GPU / CUDA / PyTorch、源码 SHA256、实际导入 `.so` 路径与哈希：用于复现。
- `extension_artifacts.group128.implementation`：本次应为 `thread_fold4_final_warp_reduce`，
  首版 `20261125_083207` 的报告没有这个标记；两轮不要混写成同一个算法版本。

配对中位比值应由每轮比值求中位数，不能用两个独立中位时间相除来替代。
三方结果同样以 `warp_reduce` 为比较基点；如需比较 group128 与 Token Rush，按同一轮的
时间计算比值。不要把 FP32 A/B 的时间直接当作 BF16 三方比较中的同一项数据。

将两形状的时间、配对比值、逐轮方向、误差和验证状态写入该次运行目录的 `SUMMARY.md`。
没有稳定收益也保留结果，后续再决定是否调整映射或读取方式。本轮无需全模型回归、NCU
权限重试或 Tile 配置扫描；确定算子收益之后，再安排受控的完整 Decode 对照。
逻辑字节数除以时间只记为逻辑吞吐，不能标注成实测 DRAM 带宽。

提交本轮原始 JSON、摘要与必要文本日志，保留源码和构建来源；`.so`、`.o`、模型权重、
Triton 缓存以及 Profiler 二进制不提交。

## 6. 本轮离线检查

开发环境完成 Python 语法、Benchmark CLI、文档 Bash 语法与差异格式检查；
原始 AdaSprint 三个 CUDA 文件的 manifest 哈希和 `warp_reduce` 源码保持一致。
定向运行结果为：

```text
test_gemv_reference_harness.py: 4 passed
test_cuda_int4_gemv_group128.py: 5 skipped（无 CUDA）
```

CPU 检查覆盖比较入口、旧报告字段、BF16 输出约定和配对比值报告。
这不验证 CUDA 编译或 GPU 结果；上机需要实际通过上述 5 项定向验收并生成两形状报告。

## 7. 后续融合与瓶颈分析的选择

先用相同的两形状 A/B 完成这次归约位置对照，保留真实结果，再决定是否继续投入同一 GEMV。
如果需要继续评估 GEMV 差距，已有 `group128_reference` 可以在同一 GPU、相同 BF16 输出约定下
对照 Token Rush；当前归档的首版 g128 报告未运行这个参考。不要仅凭源码操作数或逻辑字节数
断言硬件瓶颈。编译产物的寄存器/局部内存、SASS 访存宽度及 Shuffle 可用 CUDA binary tools
检查，它们是静态证据，不能代替运行时 stall 或 DRAM 计数器。

下一项融合优先看 `src/mini_llm/models/qwen3_5/ops.py` 的普通 `RMSNorm.forward()`，
再考虑 `DecoderLayer.forward()` 中相邻的 residual add。依据是此前
[Step 16 Profile](https://github.com/luckygala1/Mini-llm-serve-engine/blob/ed5a1e34df856acaca7dd00dfdb8ecf2dbb908c2/results/kernel_profile_step16/SUMMARY.md)：

| 历史区域 | GPU 活动时间 / Token | 说明 |
| --- | ---: | --- |
| INT4 GEMV，包含 LM Head | 21.331 ms | 主要热点；当前组内计算实验针对它，仍需同口径参考与受控改动 |
| Decoder Norm / Residual | 1.4476 ms | 当前 1408 个 Kernel 节点，优先尝试融合普通 RMSNorm |
| MLP SiLU 和乘法 | 0.1175 ms | 128 个节点；单独融合它的已测覆盖范围较小 |
| GDN Gated RMSNorm | 约 0.660 ms | 576 个节点，普通 RMSNorm 之后可单独处理 |

这是旧代码 `4960686` 的带分析工具数据，用于热点排序和收益预算，不是当前无干扰 TPOT。
区域全部耗时只是可节省的上限，新的融合 Kernel 本身仍有成本。

普通 RMSNorm 的真实契约为：FP32 中计算 `mean(x*x)` 与 `rsqrt(mean + eps)`，乘以
`1 + weight.float()` 后转回输入 dtype。第一版可以先融合这个函数，保留原 residual 路径；
后续合并 residual 时，需要保留当前 BF16 加法结果的舍入，并同时保留下一步要用的 residual。
GDN 的 gated Norm 使用不同的权重和中间 BF16 舍入规则，不能直接套用普通版本。

当前 MLP 仍是两次独立投影、SiLU、乘法、Down 投影。加载时沿输出行拼接 Gate/Up 可减少
调用，但不会减少两套量化权重的总读取字节；现有一 Block 一输出行的 Kernel 也不会自动
在同一 Block 复用两路输入。因此，不能把 Gate/Up 改为一次调用就等同于明显模型加速。

## Offline candidate for the RTX 5090 warp sweep

The previous fold4 run used eight warps per output row. This experiment
compiles four, eight and sixteen warps (128/256/512 threads) against the
same input packing, BF16 scale/min and FP32 output. Each warp traverses
every fourth, eighth or sixteenth quantization group respectively. For
gate_up (40 groups) and down (136 groups) the work per warp differs.
More warps reduce serial work but consume more threads per row. Measure
each shape before selecting a launch configuration. The engine default
and the existing five-argument group128 entry point are preserved.

Token Rush [uses shape-dependent GEMV launch configurations](https://github.com/zyhector/token-rush/blob/b592bc6d91f0ea925b6a0179cbe65d1362b96381/tokenrush/quant.py).
Here all three candidates and warp_reduce use the same rotating buffers,
separate captured graphs and five paired rounds. The starting backend
rotates between rounds. The report includes every launch configuration,
binary digest, trial, full-row comparison and eight CPU FP64 spot checks.

On the idle development GPU, run from the repository root:

```bash
bash tools/run_group128_sweep.sh
```

The script records the build, requires all 20 CUDA tests (the original
entry point and each explicit configuration), validates the four-way
report and writes the paired medians under results/int4_gemv_group128_sweep.
Use the 8-warp trial from this same run for comparisons to the old
geometry. Kernel latency and end-to-end engine TPOT require separate
measurements. No GPU timing is available from the offline implementation.
