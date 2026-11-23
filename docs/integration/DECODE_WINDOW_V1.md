# 连续 Decode Replay：一次窗口，一次回读

本阶段保留原来的单步 `engine.step()`，增加显式入口
`engine.step_decode_window(sampling_params, max_steps=4)`。
窗口内每个 token 仍执行一次完整模型 Decode；它们依赖前一步在 GPU 上生成的 token，按同一 CUDA stream 的顺序执行。
CPU 可以提前提交这些 Replay，只在窗口结束时回读结果并提交 Python 状态。

## 1. 入口与返回契约

| 入口 | 适用情况 | 输出 |
| --- | --- | --- |
| `engine.step()` | 原来的单次调度；Prefill / Eager / 单步 Graph | `sampled_tokens: {seq_id: int}` |
| `engine.step_decode_window(..., max_steps=W)` | 显式选择有限窗口；单请求、Greedy、已完成 Prefill | `sampled_token_lists: {seq_id: list[int]}`，以及执行/丢弃的 Decode 步数 |

窗口入口遇到 Prefill、多请求、非 Greedy 或不在 Graph 档位内的情况时，复用单步执行路径，
将该步的输出包装为列表，并返回 `execution="single_step"`。
正常窗口返回 `execution="graph_window"`。
因此调用者不需要把一次窗口的多个 token 塞进原来的单 token 字段。

通过 `build_hybrid_engine(..., graph_max_window_steps=4)` 设置预分配输出容量。
`max_steps` 是本次最多前进多少步；实际窗口还受到剩余输出数量、Graph 上下文档位、模型位置上限及可用 KV Block 的约束。
配置容量默认为 1，已有调用者仍使用原来的单步行为。

## 2. 按这条链路看实现

1. [`HybridEngine.step_decode_window()`](../../src/mini_llm/engine/hybrid_factory.py)：
   选择窗口或单步路径；窗口返回后处理 token、停止条件和资源释放。
2. [`HybridModelRunner.prepare_graph_window()`](../../src/mini_llm/engine/hybrid_model_runner.py)：
   检查请求历史连续性，决定窗口长度，提前为所有即将写入的位置分配 KV Block。
   返回 [`GraphDecodeWindow`](../../src/mini_llm/engine/prepared_batch.py)，其中保存第一步输入和实际步数。
3. 同一 Runner 的 `execute_graph_window()`：
   取得请求对应的 Graph Session，提交窗口，保持 pending 状态，防止另一批次提前使用尚未提交的历史。
4. [`DecodeGraphSession.replay_window()`](../../src/mini_llm/engine/cuda_graph_runner.py)：
   更新一次静态输入/Block Table，清零输出写指针，连续调用 `graph.replay()`。
5. Runner 的 `enqueue_graph_token_readback()` → `wait_graph_token_readback()`：
   把整个窗口的 GPU token 历史复制到固定 pinned CPU 缓冲区，等待一次 CUDA Event。
6. `complete_graph_window()` 与 Engine 的输出处理：
   GPU 完成后提交进度，追加可见输出，处理 EOS/长度限制；终止请求释放 Graph、KV 与 GDN 状态。

```mermaid
flowchart TD
    A["窗口入口"] --> B{"符合窗口条件"}
    B -->|否| C["执行一个普通调度步"]
    B -->|是| D["确定 W，预留 KV Block"]
    D --> E["上传一次 Block Table"]
    E --> F["连续提交 W 次完整 Decode Replay"]
    F --> G["一次窗口 D2H 与 Event 等待"]
    G --> H["提交进度，处理 EOS 与释放"]
```

本次增加的 Python `for` 循环只负责提交已经捕获的 Graph。
捕获的 GPU 工作包括当前 KV Slot 计算、Embedding、全部 Attention/GDN/MLP 层、最终 Norm、LM Head、Greedy 采样、token 回填和位置推进。
因此 W=4 是连续生成四个未知的未来 token，每一步仍是单 token Decode。

## 3. 为什么需要 GPU 输出历史

原来的 `static_next_tokens` 每次 Replay 都被覆盖。
如果连续提交四次 Replay 后仅回读这个 Tensor，只能得到第四个输出。
把同一个 Tensor 引用放进四次 Python 列表也不能保留之前的值。

Session 现在拥有固定地址的 `output_tokens` 和 GPU `output_cursor`。
捕获的一步将采样结果写到 `output_tokens[output_cursor]`，再原地推进 cursor。
窗口开始时将 cursor 归零；窗口结束时一次回读有效的前 W 个输出。
历史缓冲区属于 Session，下一窗口会覆盖；Engine 在返回前已把它转换为普通 Python token 列表。

捕获/预热阶段会恢复当前 KV 写入位置和该请求全部 GDN 状态，并复位静态输入与输出 cursor。
因此准备 Graph 不会偷偷消费生成步数，也不会使第一个实际输出从错误的历史索引开始。

## 4. KV、GDN 与 EOS 的边界

假设窗口开始时 `num_computed_tokens=P`，尚未计算的最后一个 token 位于 P。
W 次 Decode 会计算位置 `[P, P+W)`，并产生 W 个输出。
新的最后一个输出仍未作为输入执行；正常窗口完成后，`num_uncomputed_tokens` 仍等于 1。

KV 的物理池仍预分配。窗口开始前根据结束位置一次领取所需 Block，
图内通过 GPU position 和 Block Table 计算每一步的物理写入位置。
跨 Block 不需要 CPU 在窗口中途获知 token 内容。
Block Table 的 pinned staging 在先前异步复制完成前不能被覆写；Session 检查其生命周期，窗口结束的 Event 等待也为下次更新建立完成边界。

GDN 的 Conv/Recurrent 状态随每次 Replay 原地演进。
Python `processed_tokens` 在窗口 GPU 工作完成后统一提交。
准备、提交、回读和完成具有明确的 pending 状态，同一窗口不能执行两次，也不能在未完成时准备下一批。

如果第 j 个输出是 EOS：

- 返回该窗口第 1～j 个输出，包括 EOS；后续输出丢弃。
- GPU 可能已经完成剩余 W−j 步，最多额外计算 W−1 个 token。
- 等待全部已提交工作完成后释放这个请求的 Graph、KV 和 GDN。
- Sequence 记录已接受输出的进度；越过 EOS 的 GPU 状态不能继续用于恢复或复用请求。

当前 Hybrid 路径禁止 Prefix Cache 复用，也没有取消窗口中途 Replay 的机制。
本版本用有限额外计算换取较少的 CPU 往返，不承诺 EOS 一出现就立即停止 GPU。

## 5. 性能含义

W=4 时，一段 32 步 Decode 通常从 32 次 token 回读/等待变成 8 次窗口回读/等待。
这减少了 CPU 必须介入的次数，也让下一步 Replay 可以在上一结果返回 CPU 前排队。
GPU 模型计算本身仍存在依赖，不能并行执行这四个生成步。

`step_decode_window()` 当前仍是同步接口：直到整个窗口完成并取得 Python 输出才返回。
因此减少的是等待频率，不保证总 CPU 等待时间按 W 倍减少。
窗口还延后了单个 token 交给调用者的时间；较好的平均生成吞吐不等于更低的逐 token 流式延迟。
后续是否增加非阻塞 `submit/collect` 或更复杂调度，需要独立的服务需求与测量支持。

正式测速关闭逐步有限值检查、同步和打印；诊断模式可以在图内累计有限值状态，窗口完成后检查。
`runner.check_finite` 必须在首次捕获前确定；有限值检测是否进入图取决于捕获时的配置，
已有活跃 Session 时改变这个开关会被拒绝。正式测速脚本从一开始就使用 `False`。
不要把原来 Event 等待的总时长当成 GPU 空闲：它通常包含正常模型执行。
本脚本也不根据 wall time 推断 GPU 空闲时间或纯 Kernel 时间。

## 6. 最小验证与真实模型测量

先跑现有小模型测试及新增窗口测试，不重新量化，不加载 27B：

```bash
cd /workspace/Mini-llm-serve-engine
/workspace/venvs/qwen38-quant/bin/python -m pytest -q \
  tests/integration_m1m2/test_decode_window.py \
  tests/integration_m1m2/test_decode_graph.py \
  tests/integration_m1m2/test_engine.py
```

没有 CUDA 时，CUDA 测试会跳过；CPU 测试验证控制流和边界条件，不能证明真实 CUDA Capture 与模型结果正确。
有 GPU 后，上述 CUDA 小模型测试检查跨 Block、多窗口连续性、Eager/W1/W4 输出与持久状态，以及 EOS 行为。

随后使用 [`run_decode_window_benchmark.py`](../../run_decode_window_benchmark.py) 一次加载模型，
交替进行三对 W=1 与 W=4 测量。它复用已有 checkpoint 和固定 prompt，
校验 checkpoint 索引哈希，不重新生成数据或量化权重。

```bash
cd /workspace/Mini-llm-serve-engine
nvidia-smi
/workspace/venvs/qwen38-quant/bin/python run_decode_window_benchmark.py \
  --model /workspace/models/Qwen3.8-27B \
  --checkpoint /workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21 \
  --prompt-artifact /workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt \
  --window-size 4 \
  --warmup-decode-steps 4 \
  --decode-steps 32 \
  --pairs 3
```

脚本启动时检查共享 GPU 上的计算进程，有其他作业时停止。
每个试验使用新的请求并单独捕获 Graph，但模型权重只加载一次。
Prefill 产生第一个输出，然后执行相同数量的热身 Decode；W1/W4 在相同上下文位置开始计时。
计时区间包含窗口执行、一次窗口 D2H 和 CPU 输出提交，排除加载、Prefill、捕获、热身与最终资源释放。
固定长度测速不配置 EOS，以免不同样本改变测量长度；EOS 语义由小模型测试检查。

`report.json` 记录：

- Git commit/工作区状态、脚本哈希、GPU/PyTorch/CUDA、配置与 checkpoint/prompt 来源。
- 每次试验的起止位置、完整生成 ID、计时区间生成 ID、wall time、平均 TPOT 与 tokens/s。
- 实际 Replay、window、readback 次数；计时内出现 Capture、Eager 回退或窗口缩短会失败。
- W1/W4 及重复试验间的完整 token ID 一致性、KV/GDN/Graph 释放情况。
- 每个窗口尺寸的均值、中位数、最小/最大 TPOT，以及配对 wall time 比值。

W=1 也使用同一套 GPU 输出历史实现，因此比较聚焦窗口大小；它不是历史提交的原封不动复测。
INT4 Python 调用计数不会在 Replay 时递增，报告将其作为路径诊断，实际重复执行次数看 Graph Replay 计数。

目前这份文档描述实现与待执行测量口径，不包含尚未运行的 GPU 成绩。

## 7. 本轮离线验收（2026-11-23）

实现基于 `ec71e97fe5e45b656236a49182138befd891d13f` 的显式 Graph/Eager 入口继续开发。
验证环境为 Python 3.12.14、PyTorch `2.10.0+cpu`，`torch.cuda.is_available()` 为 False。

```bash
PYTHONPATH=src python -m pytest -q \
  tests/integration_m1m2/test_decode_window.py \
  tests/integration_m1m2/test_decode_graph.py \
  tests/integration_m1m2/test_graph_paged_attention.py \
  tests/integration_m1m2/test_engine.py \
  tests/test_integration.py tests/test_scheduler.py tests/test_sequence.py
```

实际结果：`38 passed, 6 skipped in 0.35s`。六个跳过项需要 CUDA。
Python 编译检查、两个 CLI 的 `--help` 和 `git diff --check` 通过。

已覆盖窗口 `[4, 4, 1]`、跨 KV 页、输出历史不别名、EOS 前缀截断与状态回收、
容量裁剪、窗口未完成时阻止重入、失败后禁止恢复、诊断 finite 标记跨步累积，
以及旧单步 Graph/Eager 路径兼容性。
CPU 模拟和张量运算不能替代真实 CUDA Graph、INT4 27B 数值检查或速度测量；
真实 GPU 测试与配对性能报告仍待上机产生。
