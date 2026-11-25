# INT4 GEMV：g128 组内计算候选

状态：新增候选的源码、构建入口与单算子对比入口；CUDA 编译、GPU 正确性和性能结果待上机归档。
开发环境没有 CUDA GPU / NVCC，CPU 检查或 skipped 不能作为 GPU 验收结果。

## 1. 本轮改变什么

当前量化格式为 `w = q * scale + min`，每行每 128 个权重共享一对 BF16 Scale/Min。
候选按组计算：

```text
group_result = scale * sum(q * x) + min * sum(x)
y[row] = sum(group_result)
```

`x[j]` 仍然逐元素读取；Scale/Min 从逐元素反量化中提取出来，在当前组的归约完成后应用一次。
与 `warp_reduce` 相比，本轮调整线程的工作分配并减少逐元素反量化乘加，同时增加每组两个
Warp 归约。这个取舍能否降低延迟必须实测。
代数等价不保证 FP32 逐 bit 相同，已有 Benchmark 会记录误差并执行数值检查。

| 层级 | 分工 |
| --- | --- |
| Block | 一行输出，256 个线程，即 8 个 Warp |
| Warp | 处理 `warp_id, warp_id+8, ...` 这些量化组 |
| Lane | 两轮各读取一个 Packed Byte，共四个权重 |
| 组内读取 | `byte_idx = group_idx * 64 + part * 32 + lane`；`j = 2 * byte_idx` |
| Warp 的 lane 0 | 对组内两项和应用 Scale/Min，并累加其负责的各组 |
| Block 最终归约 | 8 个 Warp 各写一个 FP32 值，一次 Block 同步后由首 Warp 合并 |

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

group128_run_dir="results/int4_gemv_group128/$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$group128_run_dir"
git rev-parse HEAD | tee "$group128_run_dir/commit.txt"
nvidia-smi | tee "$group128_run_dir/nvidia_smi.txt"
nvcc --version | tee "$group128_run_dir/nvcc.txt"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())" \
  | tee "$group128_run_dir/environment.txt"
```

有可用的旧 `warp_reduce` 扩展就只编译新候选；旧扩展无法导入时使用 GEMV 专项构建。
本轮不需要构建 GEMM 或加载模型。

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
