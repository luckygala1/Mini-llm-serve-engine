# 单 token 完整模型前向的 CUDA Graph

Graph 的输入是一个请求的一个 token，GPU 执行单步 Decode：根据 GPU Position/Block Table 计算 KV Slot，执行 Embedding、全部 Decoder 层、最终 Norm 和 LM Head，再做 Greedy Argmax、Token Feedback 与 Position/Seq Length/Context Length 更新。
**CPU 调度、物理 KV Block 分配、Block Table staging/传输、Python 进度提交、Token readback 和请求释放仍在图外。**

## 1. 三个入口，各自只表示一件事

| 所属类 | 方法 | 输入与输出 | 职责 |
| --- | --- | --- | --- |
| `DecodeGraphSession` | `_run_model_with_static_inputs()` | 静态输入缓冲区 → `[1, vocab_size]` logits | 把固定缓冲区交给模型，供预热和捕获调用 |
| `Qwen35ForCausalLM` | `forward_decode_token()` | `[1]` token ID → `[1, vocab_size]` logits | 执行单 token 的完整模型前向 |
| `GraphPagedAttentionBackend` | `_decode_attention()` | Q/K/V → `[1, Hq, D]` Attention 输出 | 写入当前层 KV，读取分页历史，执行 Attention 核心 |

`DecodeGraphSession.model` 是 `Qwen35ForCausalLM` 实例。
Attention 后端只接收已经投影好的 Q/K/V，不负责完整模型，也不创建 CUDA Graph。
它的公开入口是 `forward()`，由该入口选择 `_decode_attention()` 或原有 Eager 路径。

## 2. 按这个顺序读代码

下列路径均相对于仓库根目录。

1. [`src/mini_llm/engine/hybrid_model_runner.py`](../../src/mini_llm/engine/hybrid_model_runner.py)：
   `execute()` 调用 `_execute_model()`，选择 Eager 或 Graph，返回 logits 后提交 GDN 进度。
2. [`src/mini_llm/engine/cuda_graph_runner.py`](../../src/mini_llm/engine/cuda_graph_runner.py)：
   `capture()` 在 Graph 区域内调用 `_run_model_with_static_inputs()`；`replay()` 更新输入后提交图。
3. [`src/mini_llm/models/qwen3_5/model.py`](../../src/mini_llm/models/qwen3_5/model.py)：
   `forward_decode_token()` 遍历全部 `self.layers`；每层由 `DecoderLayer.forward()` 分派给 Attention 或 GDN，再执行 MLP。
4. [`src/mini_llm/attention/graph_paged.py`](../../src/mini_llm/attention/graph_paged.py)：
   `forward()` 分派到 `_decode_attention()`。这里是其中一个 Attention 层的计算。

固定输入的分配与原地复制位于
[`src/mini_llm/engine/cuda_graph_inputs.py`](../../src/mini_llm/engine/cuda_graph_inputs.py)。
该对象只持有静态 Tensor 和 metadata；`load(batch)` 原地复制数据，返回 `None`。
首次 Decode 在 Runner 中显式调用 `session.capture(batch)`、`session.replay(batch)`，
后续只调用 `session.replay(batch)`。理解输入更新时再查看该文件即可。

### 捕获时进入的模型链路

```mermaid
flowchart TD
    A["DecodeGraphSession.capture"] --> B["_run_model_with_static_inputs"]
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
    K --> L["logits"]
```

实际 27B 配置有 16 个 Attention 层和 48 个 GDN 层；小模型测试的层数由测试配置决定。
每个 Decoder 层执行其中一个分支，两类层都在完整模型前向内。
Replay 提交已捕获的 GPU 工作，不重新执行这条 Python 调用链。

普通 `Qwen35ForCausalLM.forward()` 仍用于 Prefill 和一般 Batch，内部有
`query_start_loc.tolist()` 的 CPU 请求拆分。Graph 通过 `forward_decode_token()`
直接进入固定请求的计算路径。Graph 启用条件由 Runner 的 `enable_decode_graph()` 检查。

## 3. Graph Session 的生命周期

- 首次符合条件的 Decode：保存本轮将写入的一个物理 KV 位置，以及当前请求所有 GDN 层的
  Conv/Recurrent 状态；侧流预热后原地恢复，再捕获模型前向，恢复准备阶段状态，执行一次真正的 Replay。
- 后续 Decode：`StaticDecodeInputs.load()` 原地更新 token、position、KV 写入位置、长度和 Block Table，再 Replay。
- 请求结束：先关闭 Session，再释放 KV/GDN 资源。Session 绑定请求、GDN 槽位和 owner CUDA stream。

`static_logits` 是重复使用的 GPU 输出缓冲区。下一次 Replay 会更新其内容；需要保留历史输出时由调用者复制。
GPU KV/GDN Tensor 更新在图内执行，`gdn_states.commit()` 这样的 Python 进度记录在图外执行。

Prefill、非单请求单 token 的 Batch，以及超过 `graph_max_blocks` 宽度的 Batch 走 Eager。
`decode_graph_stats.eager_fallbacks` 也包含正常 Prefill，不能把该计数直接解释为 Graph 失败。
Python 的 GEMV 调用计数不会随 Replay 增加；图提交次数看 `decode_graph_stats.replays`。

## 4. 验证与性能边界

轻量离线检查使用现有测试，不加载 27B 权重：

```bash
python -m pytest -q \
  tests/integration_m1m2/test_graph_paged_attention.py \
  tests/integration_m1m2/test_decode_graph.py \
  tests/integration_m1m2/test_engine.py
```

没有 CUDA 时，两项 Graph 捕获测试会跳过；CPU 通过不代表完整模型已在 GPU 上验证。
GPU 上继续使用同样的测试，然后才运行 `run_hybrid.py` 的真实模型检查。
后者使用已有成功的 GPTQ rebuild checkpoint 和固定 16-token prompt，并指定
`--attention-backend graph_paged --decode-graph --graph-max-blocks 4 --max-new-tokens 20`。

`graph_paged` 目前是 gather、KV heads 重复和 SDPA 组成的可捕获参考实现。
首次 Decode 包含预热与捕获成本，应与稳定 Replay 延迟分开记录；
`run_hybrid.py` 的诊断耗时也不能作为正式性能结果。


## Greedy sampling and GPU token feedback (Step 14A/14B)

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


## Step 14C: CPU-only Graph batch and GPU metadata progression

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


## Explicit asynchronous token readback

Graph Decode copies the CUDA token into a reusable pinned CPU buffer with
non_blocking=True and records a CUDA Event. LLMEngine performs CPU scheduler
bookkeeping before waiting on that Event, then reads the CPU buffer and updates
the Python Sequence. This makes D2H explicit and permits overlap with CPU-only
bookkeeping, but the synchronous step API still waits once per token before
returning sampled IDs and handling EOS. Eliminating that wait requires a pipelined
Engine API, pre-reserved KV pages, and deferred EOS/Sequence processing; this
commit does not claim multi-step asynchronous generation.
