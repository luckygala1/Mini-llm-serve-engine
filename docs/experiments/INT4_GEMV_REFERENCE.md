# INT4 GEMV：与 Token Rush Triton 参考做受控对比

本轮建立一个独立于生产模型的 GEMV 参考后端，用于判断自研 CUDA 实现与已有实现的差距。
GPU 执行结果待上机归档；本文不提供新加速数字，也不把 CPU 检查或 skipped 记作 GPU 通过。

## 1. 参考对象与加载范围

参考来自 [Token Rush 的 `tokenrush/quant.py`](https://github.com/zyhector/token-rush/blob/b592bc6d91f0ea925b6a0179cbe65d1362b96381/tokenrush/quant.py)，固定为：

| 项目 | 值 |
| --- | --- |
| Repository | `zyhector/token-rush` |
| Commit | `b592bc6d91f0ea925b6a0179cbe65d1362b96381` |
| File | `tokenrush/quant.py` |
| Git blob | `5555e9aeaa83459a5dda82315662ba171a7986a1` |
| SHA256 | `96d9bb89915c41c3611d2fa039b2f15a63ca88ecb0fad392df5e59b551ee2182` |

这份参考保留上游 GEMV 的计算与配置候选：按量化组计算 `sum(q*x)` 和 `sum(x)`，
再应用 Scale/Min；一个 Triton program 处理多个输出行。完整上游文件保存在本地
`.references/tokenrush/<commit>/quant.py`，不纳入本项目版本管理。

直接导入上游 `quant.py` 会执行默认后端选择并尝试构建 Marlin。本适配器先验证完整文件的
SHA256，再通过 AST 白名单加载所需的导入、GEMV 配置、Kernel 和调用函数，保留原始文件路径
与行号供 Triton 读取源码。不会导入 `QLinear`、构建 Marlin 或下载模型。
源文件不匹配时明确报错，不会静默使用另一版本。

| 本项目文件 | 作用 |
| --- | --- |
| `tools/prepare_tokenrush_reference.py` | 显式下载固定文件，或从已有本地文件校验导入 |
| `benchmark/reference_backends/tokenrush.py` | 加载固定参考、检查输入约定、执行 GEMV、记录来源与配置 |
| `benchmark/benchmark_int4_gemv.py` | 共享输入、输出约定、图捕获、配对计时与 JSON 报告 |
| `tests/integration_m1m2/test_cuda_int4_gemv_reference.py` | 小矩阵、非默认 Stream 与两组输入的 Graph Replay 检查 |

参考后端只用于 Benchmark。生产 `Int4Linear`、模型加载、量化权重和 Decode Graph Runner
不通过这个适配器执行。

## 2. 输入与输出约定

本轮测试单 token、无 bias GEMV：

```text
qweight: UINT8 [N, K/2]，低 nibble 对应偶数输入位置
scale / minimum: BF16 [N, K/128]
x: BF16 [K]
y: BF16 [N]（参考对比模式）
```

参考适配器要求所有输入 contiguous、位于同一 CUDA 设备，`N > 0`、`group_size=128`，
且 `K` 为 1024 的正整数倍。上游 Kernel 的 K 维没有尾部 mask；其配置候选包含
`BLOCK_K=256/512/1024`，因此不能把旧 CUDA 测试的 `K=128` 或奇数分组输入直接交给它。
N 尾部由上游 row mask 处理。

| Case | N | K | 本轮含义 |
| --- | ---: | ---: | --- |
| `gate_up` | 17408 | 5120 | 单个 gate 或 up 投影；尚未将两者合成 N=34816 |
| `down` | 5120 | 17408 | MLP down 投影 |

自研 CUDA Kernel 原生返回 FP32，参考 Kernel 原生返回 BF16。为了比较相同的输出任务，
参考对比中的 CUDA 函数在 Graph 内完成 `FP32 -> BF16`，该转换包含在正式计时中。
Triton 的 `[1,N]` 输出只做 view，形成 `[N]`。

组内代数变换会改变浮点累加顺序。检查保留所有输出的有限值检查、后端之间的全行比较，
以及 8 个选定行的 CPU FP64 参考；容差与误差统计写入 JSON。BF16 对比采用与其输出舍入
相容的容差，不沿用 FP32 实验的严格逐元素门限，也不要求一般随机输入逐 bit 一致。

## 3. 后端选择与历史结果兼容

| `--backend` | 本次比较 | `auto` 输出约定 | 默认权重副本 / Graph 调用数 |
| --- | --- | --- | --- |
| `both` | `baseline` / `warp_reduce` | FP32 | 4 / 32 |
| `reference` | `warp_reduce` / `tokenrush_triton` | BF16 | 9 / 36 |
| `reference_splitk` | `warp_reduce` / `tokenrush_splitk4` | BF16 | 9 / 36 |
| `all` | `baseline` / `warp_reduce` / `tokenrush_triton` | BF16 | 9 / 36 |

`--output-contract auto|fp32|bf16` 明确控制输出约定。包含 Token Rush 的对比必须使用 BF16。
旧 `--backend both` 的默认行为保留，不将历史 FP32 数据重新解释为 BF16 数据。

第一轮使用 `reference`：完整 K 范围的原版 Triton GEMV。可选 `reference_splitk` 使用
4 个 K 分片，并把最后的部分和归约和 BF16 转换一起放进被计时的函数。
这只是 standalone Split-K 对比，不含 Token Rush 在模型中把归约融合进 Add + RMSNorm
的收益，不能与仅写出 partials 的时间比较。

参考模式只支持 `--mode benchmark`。原 CUDA 后端的独立 profile 模式继续保留。
本轮无需 NCU，也不自动重试被权限阻止的计数器采集。

## 4. 先准备源码，再安排一次 GPU 会话

以下使用已验收云端路径。源码准备不需要加载模型或执行 GPU Kernel：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
git status -sb
git log -3 --oneline --decorate
python tools/prepare_tokenrush_reference.py
python benchmark/benchmark_int4_gemv.py --help
```

如果远端已有该版本源码，可代替下载步骤执行：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
python tools/prepare_tokenrush_reference.py \
  --source /workspace/reference/token-rush/tokenrush/quant.py
```

已有文件也必须匹配上述 SHA256。准备工具复用已有正确文件；如果目标文件不匹配则拒绝覆盖，
先检查文件来源。Benchmark 不会隐式联网。

开始 GPU 检查前：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
nvidia-smi
python -c "import torch, triton; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'triton', triton.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
PYTHONPATH=src python -c "from mini_llm.ops.int4_linear import extension; print(extension('gemv').__module__); print(extension('gemv_warp_reduce').__module__)"
```

存在其他人的 GPU 计算进程时停止，不竞争显存或终止进程。Triton 应来自当前兼容的 GPU
Python 环境；缺失或导入失败时先确认环境，不为此次比较盲目升级 PyTorch/CUDA。

如果两个 GEMV 扩展已是本次代码对应的有效构建产物，直接复用。仅在扩展缺失或源码发生变化时执行：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
MAX_JOBS=4 python setup_int4.py --gemv-only build_ext --inplace
```

随后运行一项参考后端定向检查：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
python -m pytest -q tests/integration_m1m2/test_cuda_int4_gemv_reference.py
```

检查使用 `N=17,K=5120`，覆盖 N 尾部、非默认 Stream 和两组动态输入的 Graph Replay。
CPU 环境的 skipped 不算 GPU 验收。已有 CUDA 归约专项检查不因准备这个参考后端而全部重跑。

若使用自定义参考文件位置，测试通过 `TOKENRUSH_SOURCE` 指定，Benchmark 通过
`--tokenrush-source` 指定；两者均校验同一个固定哈希。

## 5. 正式对比：只跑两个 MLP 形状

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
ref_run_dir="results/int4_gemv_reference/$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$ref_run_dir"
python benchmark/benchmark_int4_gemv.py \
  --mode benchmark --case all --backend reference \
  --output-contract bf16 \
  --weight-copies 9 --graph-calls 36 --replays 8 --pairs 5 \
  --output "$ref_run_dir/benchmark.json"
```

正式计时前先完成该 shape 的 Triton JIT/Autotune、正确性检查、专用 Stream 预热和 Graph
Capture。正式计时使用 CUDA Events；每个试验轮次先预热，再测 8 次 Graph Replay。
两个后端按 AB/BA 交替顺序执行，共 5 个配对轮次。JIT/Autotune、数据创建、Capture、
数值核对、D2H 检查和打印均不计入正式延迟。

每个形状的 Packed Weight、Scale 与 Min 共 `47,349,760` bytes。9 份数值相同、地址独立的
副本共 `426,147,840` bytes，即 **406.40625 MiB**。所有后端共享这组副本与同一个 x，
36 次图内调用按同样顺序访问，每份恰好出现 4 次。
数据来自固定 seed 的 synthetic shape-matched tensors，不是 checkpoint 权重。

扩大轮换工作集用于降低小矩阵反复驻留 L2 带来的乐观偏差；不保证每次读取都来自 DRAM，
也不复现完整 27B 模型的所有访存。JSON 中的逻辑数据量与耗时不能写成 NCU 实测带宽。

只在需要判断 down 投影的分片收益时补测：

```bash
cd /workspace/Mini-llm-serve-engine
source /workspace/venvs/qwen38-quant/bin/activate
ref_splitk_dir="results/int4_gemv_reference/$(date -u +%Y%m%d_%H%M%S)_splitk"
mkdir -p "$ref_splitk_dir"
python benchmark/benchmark_int4_gemv.py \
  --mode benchmark --case down --backend reference_splitk \
  --output-contract bf16 \
  --weight-copies 9 --graph-calls 36 --replays 8 --pairs 5 \
  --output "$ref_splitk_dir/benchmark.json"
```

不要为这轮对比重新加载完整模型、重做量化质量评测或运行无目的配置扫描。

## 6. 如何读报告并决定下一步

报告记录后端名称与输出约定、输入形状和工作集、每轮实际延迟、具名配对比值、数值误差，
以及实际加载的 CUDA `.so` 路径/哈希、上游 commit/源码哈希、Triton 版本与所选配置（可获取时）。
CUDA callable 的输出转换不会替代原扩展的二进制来源记录。

先检查 `passed` 和数值结果，再看比较对象、输出约定、轮换集合与计时范围，最后看配对比值。
比值要按报告记录的 numerator/denominator 后端解释，不能从两个独立中位数反推配对中位比值。
BF16 参考对比与历史 FP32 归约对比应作为两项不同实验保存。

如果参考明显领先，下一步优先分析其组内计算和多输出行分块，将可解释的设计实现到自研
CUDA 候选中；g128 编译期特化可以是该候选的一部分。若差异很小或不稳定，保留数据，
根据已有完整模型时间分解选择其他热点。单算子收益需要一次范围受控的完整 Decode 对照，
才能报告为模型 TPOT 收益。

原始 JSON 和必要的文本日志纳入版本管理；参考源码副本、`.so`、`.o`、Triton 编译缓存和
Profiler 二进制留在本地。提交前查看：

```bash
cd /workspace/Mini-llm-serve-engine
git status -sb
git diff --stat
git diff --check
```

这轮参考没有接入模型默认后端；即使参考计时更快，也不自动替换 401 个生产 Linear。

## 7. 本轮离线验证

本地环境无 CUDA GPU 和 Triton。已完成 Python 语法检查、两个 CLI 的帮助输出、
固定源码的哈希校验与本地导入，以及实验接口检查：

```text
test_gemv_reference_harness.py: 3 passed
test_cuda_int4_gemv_reference.py: 1 skipped（无 CUDA）
```

CPU 检查覆盖旧 FP32 命令兼容、新 BF16 比较约定、错误数值/类型的拒绝，
以及上游不支持的 K 与源文件变化的拒绝。实际 Triton JIT、GPU 正确性、Graph Replay
和两形状延迟仍需按上面的命令上机执行；本轮没有生成新的 GPU 性能数字。
