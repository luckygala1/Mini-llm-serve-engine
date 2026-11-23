# 单步 CUDA Graph：显式执行入口与捕获范围

本文说明原有 `engine.step()` 的单步路径。新增的有限窗口入口、统一回读和 EOS 处理见
[Decode Window v1](DECODE_WINDOW_V1.md)；两者复用同一套完整模型 Graph Session。

Graph 的输入是一个请求的一个 token，GPU 执行单步 Decode：根据 GPU Position/Block Table 计算 KV Slot，执行 Embedding、全部 Decoder 层、最终 Norm 和 LM Head，再做 Greedy Argmax、Token Feedback 与 Position/Seq Length/Context Length 更新。
**CPU 调度、物理 KV Block 分配、Block Table staging/传输、Python 进度提交、Token readback 和请求释放仍在图外。**

## 1. 从 Engine 的两条执行路径开始

[`LLMEngine.step()`](../../src/mini_llm/engine/llm_engine.py) 先调度一次，再由
`_execute_scheduled_step()` 显式选择单步 Eager 或 Graph。
它先调用 `runner.can_use_decode_graph(scheduled, seq_map, sampling_params)`，然后进入明确的准备和执行方法。
窗口入口在不满足窗口条件时也复用这个单步执行函数，不再次调用 Scheduler。

| 路径 | 准备入口 | 执行入口 | 模型执行与返回值 |
| --- | --- | --- | --- |
| Eager | `prepare_eager()` → `PreparedBatch` | `execute_eager()` | 直接调用 `model(...)`，返回 logits |
| Graph Decode | `prepare_graph_decode()` → `GraphDecodeBatch` | `execute_graph_decode()` | 首次创建并捕获 Session，随后 `session.replay()`，直接返回 `(logits, next_tokens)` |

基础 `ModelRunner` 的 Graph 查询始终返回 False；`HybridModelRunner` 检查 Graph 是否启用、
单请求单 token、Greedy、已完成 Prompt，以及上下文是否在 Graph 档位内。
两条 Hybrid 路径共用资源校验和 GDN 进度提交；各自的方法只执行名字对应的路径。

```mermaid
flowchart TD
    A["LLMEngine.step"] --> B{"can_use_decode_graph"}
    B -->|True| C["prepare_graph_decode"]
    C --> D["execute_graph_decode"]
    D --> E["session.replay → graph.replay"]
    B -->|False| F["prepare_eager"]
    F --> G["execute_eager"]
    G --> H["model(...)：Eager 前向"]
```

Graph 分支直接取得 GPU token，按 **enqueue readback → Scheduler 记账 → wait readback**
的顺序交给 CPU。Eager 分支在图外调用 Sampler，记账后通过 `.tolist()` 读取结果。
两者最后共用 Sequence 追加、EOS 判断和资源释放。单步接口仍然每 token 等待一次；
需要窗口生成时显式调用 `HybridEngine.step_decode_window()`。

## 2. 模型内部的三个入口

| 所属类 | 方法 | 输入与输出 | 职责 |
| --- | --- | --- | --- |
| `DecodeGraphSession` | `_run_model_with_static_inputs()` | 静态输入缓冲区 → `[1, vocab_size]` logits | 把固定缓冲区交给模型，供预热和捕获调用 |
| `Qwen35ForCausalLM` | `forward_decode_token()` | `[1]` token ID → `[1, vocab_size]` logits | 执行单 token 的完整模型前向 |
| `GraphPagedAttentionBackend` | `_decode_attention()` | Q/K/V → `[1, Hq, D]` Attention 输出 | 写入当前层 KV，读取分页历史，执行 Attention 核心 |

`DecodeGraphSession.model` 是 `Qwen35ForCausalLM` 实例。
Attention 后端只接收已经投影好的 Q/K/V，不负责完整模型，也不创建 CUDA Graph。
它的公开入口 `forward()` 按输入形状和阶段选择单 token Decode 或通用 Attention 实现。
`_decode_attention()` 也可以被 Eager 调用；是否提交 CUDA Graph，由上面的 Engine / Session 决定。

## 3. 按这个顺序读代码

下列路径均相对于仓库根目录。

1. [`src/mini_llm/engine/llm_engine.py`](../../src/mini_llm/engine/llm_engine.py)：
   从 `step()` 进入 `_execute_scheduled_step()`，看明确的 Graph / Eager 分支及采样、回读顺序。
2. [`src/mini_llm/engine/hybrid_model_runner.py`](../../src/mini_llm/engine/hybrid_model_runner.py)：
   看 `prepare_graph_decode()` 如何建立 CPU 执行计划，再看 `execute_graph_decode()` 如何捕获和重放。
   对照 `prepare_eager()` / `execute_eager()`，后者才直接调用普通模型前向。
3. [`src/mini_llm/engine/cuda_graph_runner.py`](../../src/mini_llm/engine/cuda_graph_runner.py)：
   `capture()` 捕获 `_run_decode_step_static()`，其中包含模型、采样和 GPU 状态推进；
   `replay()` 复用 `replay_window(..., num_steps=1)`，更新静态输入后调用一次 `graph.replay()`。
4. [`src/mini_llm/models/qwen3_5/model.py`](../../src/mini_llm/models/qwen3_5/model.py)：
   `forward_decode_token()` 遍历全部 `self.layers`；每层由 `DecoderLayer.forward()` 分派给 Attention 或 GDN，再执行 MLP。
5. [`src/mini_llm/attention/graph_paged.py`](../../src/mini_llm/attention/graph_paged.py)：
   `forward()` 分派到 `_decode_attention()`。这里是其中一个 Attention 层的计算。

固定输入的分配与原地复制位于
[`src/mini_llm/engine/cuda_graph_inputs.py`](../../src/mini_llm/engine/cuda_graph_inputs.py)。
当前 Graph 路径使用 `load_graph_batch()`：首次或反馈失效时初始化 token、position 和长度，
后续沿用 GPU 回填状态；只在 Block Table 内容变化时上传，并检查 pinned staging 的前次传输已完成。
首次 Decode 在 `execute_graph_decode()` 的 Session 初始化中调用 `session.capture(batch)`，再调用 `session.replay(batch)`，
后续只调用 `session.replay(batch)`。理解输入更新时再查看该文件即可。

### 捕获时进入的模型链路

```mermaid
flowchart TD
    A["DecodeGraphSession.capture"] --> S["_run_decode_step_static：更新 KV Slot"]
    S --> B["_run_model_with_static_inputs"]
    B --> C["Qwen35ForCausalLM.forward_decode_token"]
    C --> D["Embedding 与 RoPE"]
    D --> E["DecoderLayer.forward"]
    E --> F["PagedAttention.forward"]
    E --> G["GatedDeltaNet.forward"]
    F --> H["GraphPagedAttentionBackend.forward"]
    H --> I["_decode_attention"]
    I --> J["残差与 MLP"]
    G --> J
    J -->|还有下一层| E
    J -->|所有层完成| K["最终 Norm 与 LM Head"]
    K --> L["logits → Greedy Argmax"]
    L --> M["回填 token，推进 GPU position 与长度"]
```

实际 27B 配置有 16 个 Attention 层和 48 个 GDN 层；小模型测试的层数由测试配置决定。
每个 Decoder 层执行其中一个分支，两类层都在完整模型前向内。
Replay 提交已捕获的 GPU 工作，不重新执行这条 Python 调用链。

普通 `Qwen35ForCausalLM.forward()` 仍用于 Prefill 和一般 Batch，内部有
`query_start_loc.tolist()` 的 CPU 请求拆分。Graph 通过 `forward_decode_token()`
直接进入固定请求的计算路径。`enable_decode_graph()` 检查设备和 Attention 后端；
每轮是否走单步 Graph 由 `can_use_decode_graph()` 判断，并在 `LLMEngine` 的显式执行分支中分流。

## 4. Graph Session 的生命周期

- 首次符合条件的 Decode：保存本轮将写入的一个物理 KV 位置，以及当前请求所有 GDN 层的
  Conv/Recurrent 状态；侧流预热后原地恢复，再捕获完整 Decode 步骤，恢复准备阶段状态，执行一次真正的 Replay。
- 后续 Decode：`StaticDecodeInputs.load_graph_batch()` 更新 Block Table，再 Replay；
  token 和位置在 GPU 上推进，KV 写入位置由图内 GPU 索引计算。
- 请求结束：先关闭 Session，再释放 KV/GDN 资源。Session 绑定请求、GDN 槽位和 owner CUDA stream。

`static_logits` 和 `static_next_tokens` 是重复使用的 GPU 输出缓冲区。
下一次 Replay 会更新其内容。窗口路径另有固定 `output_tokens` 和 GPU cursor，保存该窗口每一步的输出；
单步入口使用同一实现但仍返回原来的 `(logits, next_tokens)`。
GPU KV/GDN Tensor 更新在图内执行，`gdn_states.commit()` 这样的 Python 进度记录在图外执行。

Prefill、非 Greedy、非单请求单 token 的 Batch，以及超过 `graph_max_blocks` 宽度的 Batch 走 Eager。
`decode_graph_stats.eager_fallbacks` 也包含正常 Prefill，不能把该计数直接解释为 Graph 失败。
Python 的 GEMV 调用计数不会随 Replay 增加；图提交次数看 `decode_graph_stats.replays`。

## 5. 验证与性能边界

轻量离线检查使用现有测试，不加载 27B 权重：

```bash
python -m pytest -q \
  tests/integration_m1m2/test_graph_paged_attention.py \
  tests/integration_m1m2/test_decode_graph.py \
  tests/integration_m1m2/test_engine.py
```

没有 CUDA 时，依赖 CUDA 的测试会跳过；CPU 通过不代表完整模型已在 GPU 上验证。
GPU 上继续使用同样的测试，然后才运行 `run_hybrid.py` 的真实模型检查。
后者使用已有成功的 GPTQ rebuild checkpoint 和固定 16-token prompt，并指定
`--attention-backend graph_paged --decode-graph --graph-max-blocks 4 --max-new-tokens 20`。

`graph_paged` 目前是 gather、KV heads 重复和 SDPA 组成的可捕获参考实现。
首次 Decode 包含预热与捕获成本，应与稳定 Replay 延迟分开记录；
`run_hybrid.py` 开启逐步有限值检查、同步与打印，其诊断耗时不能作为正式性能结果。


## 历史记录

以下保留各阶段当时的说明。旧入口名称与 `.tolist()` 调用描述属于对应历史版本；
当前执行 API 和回读顺序以上面的第 1～5 节为准，现有实验结果不因本次整理而改变。

### Step 14A/14B — Greedy sampling and GPU token feedback (`4cae061`)

For single-request Decode with temperature=0, the captured graph now performs
argmax after the whole-model forward and copies that token into the fixed
StaticDecodeInputs.input_ids buffer. The next replay reads this GPU-resident
token directly. HybridModelRunner exposes the captured token once to
LLMEngine; the Engine still calls .tolist() to update the Python Sequence,
but it does not call the Python Sampler again for Graph Decode.

Prefill and non-greedy sampling remain Eager. If an Eager fallback occurs after
a Graph session exists, the session invalidates its feedback flag so the next
Graph replay reloads the CPU-authoritative token rather than reusing a stale one.

ModelRunner.prepare_inputs() still creates the batch input_ids tensor from the
Python Sequence. Graph replay no longer copies that tensor into the static model
input when feedback is valid, but eliminating the unused per-step batch token
allocation/transfer is a separate follow-up optimization.


### Step 14C — CPU-only Graph batch and GPU metadata progression (`d501b37`)

Graph-eligible Decode steps use GraphDecodeBatch, a frozen Python-only record.
HybridModelRunner.prepare_graph_inputs() asks the CPU BlockManager to allocate
physical blocks, then returns scalar token/position/length values and a tuple of
physical block IDs. It does not construct per-step GPU input, position, length,
or slot-mapping tensors. Eager and Prefill continue using PreparedBatch.

StaticDecodeInputs owns fixed GPU buffers and a fixed pinned CPU Block Table
staging buffer. Each Graph step updates the staging table and copies it into the
fixed GPU Block Table. The captured step computes the current physical KV slot
from GPU Position and Block Table, runs the full model, performs Greedy Argmax,
feeds the next token into the fixed input buffer, and increments Position,
Sequence Length, and Context Length. CPU BlockManager still allocates physical
pages before the next replay. CPU .tolist() still synchronizes to update the
Python Sequence, so this is not a CPU-free generation loop.

The pinned host Block Table staging buffer is reused. The current Engine reads
the sampled token with .tolist() before the next step, which synchronizes the
prior replay and its asynchronous host-to-device table copy before staging
memory is overwritten. If token readback is later made asynchronous, staging
buffer lifetime must be redesigned (for example with per-step events or a ring).


### Step 15A — Explicit asynchronous token readback (`649cbcb`)

Graph Decode copies the CUDA token into a reusable pinned CPU buffer with
non_blocking=True and records a CUDA Event. LLMEngine performs CPU scheduler
bookkeeping before waiting on that Event, then reads the CPU buffer and updates
the Python Sequence. This makes D2H explicit and permits overlap with CPU-only
bookkeeping, but the synchronous step API still waits once per token before
returning sampled IDs and handling EOS. Eliminating that wait requires a pipelined
Engine API, pre-reserved KV pages, and deferred EOS/Sequence processing; this
commit does not claim multi-step asynchronous generation.
