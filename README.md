# Mini-vLLM · 单 GPU 大模型推理引擎

> A minimal, educational LLM inference engine with token-budget scheduling, paged KV cache, whole-block prefix caching, and reproducible TTFT benchmarks.


## 1. 当前实现

| 模块 | 实现说明 | 核心文件 |
| --- | --- | --- |
| Scheduler | Waiting/Running 队列，按 `max_num_batched_tokens` 分配 Token Budget，支持分块 Prefill 与多请求执行 | [`scheduler.py`](src/mini_llm/engine/scheduler.py) |
| Sequence | 维护 Prompt、已生成 Token、已计算 Token 和结束状态 | [`sequence.py`](src/mini_llm/engine/sequence.py) |
| BlockManager | 物理 KV Block 分配/回收、Block Table、整块链式 Hash Prefix Cache、引用计数 | [`block_manager.py`](src/mini_llm/engine/block_manager.py) |
| KVCacheManager | 预分配 K/V Tensor，构造 `slot_mapping` 和 Batch Block Table | [`kv_cache_manager.py`](src/mini_llm/engine/kv_cache_manager.py) |
| ModelRunner | 基础 Eager 路径：`prepare_eager()` 构造变长 Batch，`execute_eager()` 执行模型 | [`model_runner.py`](src/mini_llm/engine/model_runner.py) |
| HybridModelRunner | 为混合 Attention/GDN 模型提供显式的 Eager 与 Graph Decode 入口，共用资源校验和进度提交 | [`hybrid_model_runner.py`](src/mini_llm/engine/hybrid_model_runner.py) |
| Decode Window | 预留窗口所需 KV，连续重放完整 Decode Graph，统一回读 GPU token 历史 | [`hybrid_factory.py`](src/mini_llm/engine/hybrid_factory.py) / [`cuda_graph_runner.py`](src/mini_llm/engine/cuda_graph_runner.py) |
| Attention | 从分页物理 KV Block 读取历史 K/V，执行因果注意力（基础参考实现，性能未优化） | [`naive.py`](src/mini_llm/attention/naive.py) |
| Engine & Sampler | 调度、执行、采样、状态回写与结束后资源释放 | [`llm_engine.py`](src/mini_llm/engine/llm_engine.py) |

### Hybrid INT4 与 Decode Graph

`run_hybrid.py` 接入 Qwen 混合 Attention/GDN 模型及自研 INT4 算子。
可选的 `--decode-graph` 捕获**单 token 的完整 Decode 步骤**：模型前向、Greedy Argmax、
下一 token 回填和 GPU 位置更新。CPU 仍负责调度、物理 KV Block 分配、Block Table 上传、
token 回读、进度提交和结束处理。Hybrid 路径暂不支持 Prefix Cache。

新增可选的 `--decode-window-size 4`：一次提前预留最多 4 步所需 KV Block，连续提交
4 次自回归 Replay，再统一回读 token 列表。每步的输入、位置和 KV/GDN 状态在 GPU 上推进，
每个生成 token 都保存到固定地址的历史缓冲区。窗口内遇到 EOS 时只返回到首个 EOS 为止，
等待已提交工作完成后释放该请求的全部状态。默认单步接口保持不变。

阅读时先看 [`LLMEngine.step()`](src/mini_llm/engine/llm_engine.py) 中的
`can_use_decode_graph()` 分支，再看 [调用链与捕获范围](docs/integration/DECODE_GRAPH_V1.md)。
`DecodeGraphSession` 管捕获与重放，`Qwen35ForCausalLM.forward_decode_token()` 跑整模型，
`GraphPagedAttentionBackend._decode_attention()` 只计算一个 Attention 层的核心。
下方原有运行示例与 Prefix Cache 实验使用 Qwen2.5 路径。

窗口路径从 [`HybridEngine.step_decode_window()`](src/mini_llm/engine/hybrid_factory.py) 开始阅读，
完整接口、停止语义和上机命令见 [Decode Window v1](docs/integration/DECODE_WINDOW_V1.md)。
窗口减少回读和主机介入次数；实际 TPOT 收益需要
[`run_decode_window_benchmark.py`](run_decode_window_benchmark.py) 的配对测量，不能从窗口大小推导加速比。

### INT4 GEMV 归约候选

新增独立的 `--gemv-backend warp_reduce`：8 个 warp 分别先求和，再通过 8 个 shared float
和一次 block barrier 完成跨 warp 归约。默认仍是 `baseline`；完整模型收益需单独验证。
原始 AdaSprint CUDA 文件和来源哈希保持不变，权重布局、反量化循环及 Prefill GEMM 保持一致。
单算子 A/B、3 项定向 CUDA 检查和 NCU 命令见
[INT4 GEMV 归约实验](docs/experiments/INT4_GEMV_WARP_REDUCE.md)。后端须在 Graph capture 前选定。

### INT4 GEMV 参考对比

单算子脚本新增 `--backend reference`，对比自研 `warp_reduce` 与固定版本 Token Rush 的
Triton GEMV。两边消费相同的 UINT4 权重、BF16 Scale/Min 和输入，并统一返回 BF16；
CUDA 侧的 FP32→BF16 转换计入 Graph 计时。参考源码单独下载并校验 SHA256，
JIT/Autotune 在捕获前完成；不加载完整模型，也不改变生产后端。
原 `--backend both` 保留两个 CUDA 实现的 FP32 对比语义。
准备参考源码、定向检查、两形状 A/B 和结果口径见
[INT4 GEMV 参考实验](docs/experiments/INT4_GEMV_REFERENCE.md)。

### INT4 GEMV g128 组内计算候选

当前 `group128` 候选让每个线程先合并同组四个元素的 `sum(q*x)` 和 `sum(x)`，
应用当前组的 Scale/Min 并累加；全部组处理完后才做 Warp 归约。
保留一 Block 一行、256 线程与 FP32 输出。首版“每组归约”的源码和 GPU 结果保留在历史提交中。
`--backend group128_ab` 比较 `warp_reduce` / `group128`；
`--backend group128_reference` 加入固定 Token Rush 参考，统一 BF16 输出。
两种新比较默认轮换 9 份权重、图内调用 36 次，分别保存输出约定与逐轮结果。
可用 `setup_int4.py --group128-only build_ext --inplace` 只构建新候选。
新 `.so` 导出实现标记，Benchmark 拒绝把首版二进制作为当前版本计时。
当前调整后的候选仍需重新编译和上机确认；
代码说明、定向验收与完整命令见 [g128 组内计算实验](docs/experiments/INT4_GEMV_GROUP128.md)。

### 单轮数据流

`Scheduler.schedule()` 产生本轮计划后，`LLMEngine.step()` 显式选择执行路径：

| 路径 | 准备 | 执行 | 采样与回读 |
| --- | --- | --- | --- |
| Eager：基础引擎、Hybrid Prefill 或不符合 Graph 条件的批次 | `prepare_eager()` → `PreparedBatch` | `execute_eager()` → `model(...)` | 图外 Sampler，然后 `.tolist()` |
| Graph：已启用、单请求、单 token、Greedy、上下文在捕获档位内 | `prepare_graph_decode()` → `GraphDecodeBatch` | `execute_graph_decode()` → `session.replay()` → `graph.replay()` | 图内 Argmax；返回 GPU token，提交 pinned D2H 并等待 Event |
| Graph Window：显式调用 `step_decode_window()`、仅一个活跃请求、Greedy | `prepare_graph_window()` → `GraphDecodeWindow`，预留全部窗口页 | `execute_graph_window()` → `session.replay_window()` → 多次 `graph.replay()` | 图内保存每步 token；一次 D2H / Event 等待后提交状态并处理停止条件 |

原有 `step()` 返回 `{seq_id: token_id}`，其中单步 Graph 仍然每 token 等待一次。
新增 `step_decode_window()` 返回 `sampled_token_lists`，并报告实际执行步数和 EOS 后丢弃的输出数。
它在 Prefill 或不满足窗口条件时执行一次原有单步路径，不重复调度。
窗口回读顺序为 **连续提交 Replay → 提交 D2H → 等待 Event → 提交 GDN 进度 →
追加有效输出并记账 → 结束时释放状态**。这会增加输出交付的批量和等待间隔，适用于当前单请求实验；
尚未实现跨请求的异步调度或即时取消已排队的 EOS 后计算。

### Prefix Cache 机制

- 一个物理 Block 存储固定数量的 Token 的 K/V；每个请求使用 `block_table` 将逻辑块映射到物理块。
- 完整 Block 的缓存键基于 **当前 Block 的 Token IDs + 父 Block Hash** 生成，保证相同局部 Token、不同前缀上下文不会被直接视为同一缓存。
- 新请求在调度时寻找最长的可复用整块前缀，命中后复用对应物理块，跳过这部分 Prefill 计算；剩余 Prompt 继续正常执行。
- 请求结束会释放其 Block 引用；可复用且没有活跃引用的 Block 可暂留于缓存池，内存需要重新分配时再被覆盖。


## 2. 本地/服务器运行

### 依赖

- Python ≥ 3.10
- PyTorch（CUDA GPU 推理需要可用的 NVIDIA Driver 与 CUDA 运行环境）
- Transformers、Safetensors
- 测试依赖：pytest
- 模型：`Qwen/Qwen2.5-0.5B-Instruct` 的**本地权重目录**（模型权重不在仓库中）

```bash
python -m pip install -e .
python -m pip install pytest
```

在项目根目录执行：

```bash
python run.py \
  --model /workspace/models/Qwen2.5-0.5B-Instruct \
  --device cuda \
  --prompt "解释一下 CUDA 是什么" \
  --max-new-tokens 64
```

`--model` 应指向本机实际下载的 Hugging Face 模型目录；上述路径只是原服务器示例。入口脚本 **没有调用 `transformers.generate()`**，而是使用仓库中的自有调度、模型前向与采样路径。

CPU 侧小模型单元/集成测试（不需要下载 Qwen 权重）：

```bash
python -m pytest -q
```

相关测试包含 Sequence、Token Budget、变长 Batch、Chunked Prefill 与 Prefix Cache 的功能检查。GPU 真实性能测试需要独立运行下述 Benchmarks。

## 3. Benchmark：Prefix Cache A/B

**硬件：** NVIDIA RTX 5880 Ada（48 GB）；**模型：** Qwen2.5-0.5B-Instruct；**注意力后端：** NaivePagedAttention；**KV Block Size：** 16。

测试流程：对每组长度，先运行 Request A 写入可复用前缀，再测共享前缀但末尾问题不同的 Request B；Cache OFF 和 ON 使用**独立 Engine**，且预先完成 GPU 预热；每组 3 次，交替 ON/OFF 执行顺序。测量从请求 admission 到首个输出 Token 采样完成的 GPU 同步 TTFT，使用 3 次的**中位数**。每次仅生成 1 个 Token，不代表持续 Decode 性能。

| 实际 Request B Prompt | Cache OFF TTFT (ms) | Cache ON TTFT (ms) | 命中 Token | 待计算 Token (ON) | TTFT 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ≈691 | 34.50 | 33.11 | 672 | 19 | **1.04×** |
| ≈1,322 | 47.09 | 38.88 | 1,296 | 26 | **1.21×** |
| ≈2,580 | 148.48 | 50.97 | 2,560 | 20 | **2.91×** |

> 最长一档实测为约 2,580 Token：148.48 ms → 50.97 ms（中位数，2.91×，TTFT 下降约 65.7%）。
>
> 注意：结果是**已缓存共享前缀的同一自研实现内部 ON/OFF 对照**，不是相对于官方 vLLM 的速度提升，也不表示所有负载均可获得相同收益。原始记录中每次测试的首 Token ID 一致，但这不是完整模型数值一致性的证明。仅测量了 3 次重复，置信范围有限。

原始 CSV：[benchmark/prefix_ttft_ab.csv](benchmark/prefix_ttft_ab.csv)；对应脚本：[benchmark/benchmark_prefix_ttft_ab.py](benchmark/benchmark_prefix_ttft_ab.py)。

复现命令：

```bash
python benchmark/benchmark_prefix_ttft_ab.py \
  --model /workspace/models/Qwen2.5-0.5B-Instruct \
  --lengths 512 1024 2048 \
  --repeats 3 \
  --csv benchmark/prefix_ttft_ab.csv
```

其他实验脚本：`benchmark_single.py`（TTFT/TPOT）、`benchmark_batch.py`（1/2/4/8 请求）、`benchmark_kv_memory.py`（上下文长度与 PyTorch 峰值显存分配）、`benchmark_prefix_verify.py`（整块缓存命中功能验证）。详见 [benchmark/README.md](benchmark/README.md)。

## 4. 项目结构

```text
.
├── run.py                         # 运行 Qwen2.5 单请求示例
├── run_hybrid.py                  # Hybrid INT4 / Decode Graph 集成验证
├── run_decode_window_benchmark.py # 一次加载模型，配对测量 W=1 / W=4
├── src/mini_llm/
│   ├── engine/                    # Scheduler / Sequence / KV Cache / ModelRunner
│   ├── attention/                 # Naive paged causal attention 与实验性适配器
│   ├── models/qwen2_5/             # Qwen2 模型与权重加载
│   ├── models/qwen3_5/             # Hybrid 模型与 INT4 权重加载
│   ├── ops/                       # 自研 INT4 算子适配
│   ├── sampler.py
│   └── sampling_params.py
├── benchmark/
│   ├── benchmark_prefix_ttft_ab.py
│   ├── benchmark_prefix_verify.py
│   ├── benchmark_batch.py
│   ├── benchmark_single.py
│   ├── benchmark_kv_memory.py
│   └── prefix_ttft_ab.csv
└── tests/                          # 小模型 CPU 正确性测试
```

