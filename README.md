# Mini-vLLM · 单 GPU 大模型推理引擎

> A minimal, educational LLM inference engine with token-budget scheduling, paged KV cache, whole-block prefix caching, and reproducible TTFT benchmarks.


## 1. 当前实现

| 模块 | 实现说明 | 核心文件 |
| --- | --- | --- |
| Scheduler | Waiting/Running 队列，按 `max_num_batched_tokens` 分配 Token Budget，支持分块 Prefill 与多请求执行 | [`scheduler.py`](src/mini_llm/engine/scheduler.py) |
| Sequence | 维护 Prompt、已生成 Token、已计算 Token 和结束状态 | [`sequence.py`](src/mini_llm/engine/sequence.py) |
| BlockManager | 物理 KV Block 分配/回收、Block Table、整块链式 Hash Prefix Cache、引用计数 | [`block_manager.py`](src/mini_llm/engine/block_manager.py) |
| KVCacheManager | 预分配 K/V Tensor，构造 `slot_mapping` 和 Batch Block Table | [`kv_cache_manager.py`](src/mini_llm/engine/kv_cache_manager.py) |
| ModelRunner | 将多个请求展开为变长 Token Batch，构造 `query_start_loc` 等元数据并执行模型 | [`model_runner.py`](src/mini_llm/engine/model_runner.py) |
| Attention | 从分页物理 KV Block 读取历史 K/V，执行因果注意力（基础参考实现，性能未优化） | [`naive.py`](src/mini_llm/attention/naive.py) |
| Engine & Sampler | 调度、执行、采样、状态回写与结束后资源释放 | [`llm_engine.py`](src/mini_llm/engine/llm_engine.py) |

### Hybrid INT4 与 Decode Graph

`run_hybrid.py` 接入 Qwen 混合 Attention/GDN 模型及自研 INT4 算子。
可选的 `--decode-graph` 捕获**单 token 的完整模型前向**，输出 logits；
调度、采样和请求进度提交仍由 Engine 执行。Hybrid 路径暂不支持 Prefix Cache。

阅读 Graph 代码时，从 [调用链与捕获范围](docs/integration/DECODE_GRAPH_V1.md) 开始：
`DecodeGraphSession` 管捕获与重放，`Qwen35ForCausalLM.forward_decode_token()` 跑整模型，
`GraphPagedAttentionBackend._decode_attention()` 只计算一个 Attention 层的核心。
下方原有运行示例与 Prefix Cache 实验使用 Qwen2.5 路径。

### 单轮数据流

```text
Sequence / Request
       │
       ▼
Scheduler (admission, cache lookup, token budget)
       │  num_scheduled_tokens
       ▼
ModelRunner.prepare_inputs()
       │  input_ids, positions, query_start_loc,
       │  slot_mapping, block_table
       ▼
Qwen2ForCausalLM + NaivePagedAttentionBackend
       │  写入新 K/V，读取已有分页 KV Cache
       ▼
Sampler → Sequence 更新 → 释放请求的 Block 引用
```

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
├── src/mini_llm/
│   ├── engine/                    # Scheduler / Sequence / KV Cache / ModelRunner
│   ├── attention/                 # Naive paged causal attention 与实验性适配器
│   ├── models/qwen2_5/           # Qwen2 模型与权重加载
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

