# Mini LLM Serve Engine

Mini Engine 是一个自研的单 GPU 大模型推理引擎，包含请求调度、分页 KV Cache、分块 Prefill、模型执行和采样。基础路径运行 Qwen2.5，Hybrid 路径接入 27B INT4 混合 Attention / Gated DeltaNet（GDN）模型。

在 RTX 5090 上使用公共 Shared-W4 AWQ 权重、单请求贪心生成时，128 和 2048 token 输入的稳态 Decode 分别达到 **90.91 和 90.85 tok/s**，约 **11 ms/token**。每步执行完整的 27B 模型，无投机解码。

## 推理引擎

| 模块 | 每轮负责什么 |
| --- | --- |
| [Scheduler](src/mini_llm/engine/scheduler.py) 与 [Sequence](src/mini_llm/engine/sequence.py) | 管理等待和运行队列，按 token 预算调度多个请求，把长 Prompt 拆成 Prefill chunk。Sequence 跟踪输入、输出、已计算位置与停止状态。 |
| [BlockManager](src/mini_llm/engine/block_manager.py) 与 [KVCacheManager](src/mini_llm/engine/kv_cache_manager.py) | 预分配 KV 页，为每个请求维护逻辑块到物理页的映射。Qwen2.5 路径支持整块 Prefix Cache，以当前块 token 和父块哈希匹配共享前缀，用引用计数管理复用。 |
| [ModelRunner](src/mini_llm/engine/model_runner.py) 与 [HybridModelRunner](src/mini_llm/engine/hybrid_model_runner.py) | 构造变长 Eager Batch 或 Graph Decode 输入。Hybrid 模型有 16 层 Attention 与 48 层 GDN，Attention 读写分页 KV，[GDN 状态管理器](src/mini_llm/engine/gdn_state_manager.py) 为每个请求分配卷积和递归状态。 |
| [LLMEngine](src/mini_llm/engine/llm_engine.py) 与 [Sampler](src/mini_llm/sampler.py) | 分派 Prefill 和 Decode，采样或回读 token，再提交序列进度。遇到停止条件后回收请求的 KV 和状态。 |

Hybrid 请求先走 Eager Prefill。满足单请求、单 token、贪心采样和容量条件时，[DecodeGraphSession](src/mini_llm/engine/cuda_graph_runner.py) 将 64 层前向、LM head、Argmax、token 回填和位置推进一起捕获。CPU 负责页分配、结果回读和停止判断。可选的 [Decode Window](src/mini_llm/engine/hybrid_factory.py) 预留窗口内所需 KV 页，连续 Replay 后统一回读。下面的性能对照使用单请求稳态 Decode。

### 跑一个请求

Python 3.10+。用本地 Qwen2.5 权重运行自有引擎，示例使用 CPU。

```bash
python -m pip install -e .
python run.py \
  --model /path/to/Qwen2.5-0.5B-Instruct \
  --device cpu --max-new-tokens 32 \
  --prompt "解释一下 CUDA 是什么"
```

[Hybrid INT4 入口](run_hybrid.py) 读取模型目录、量化 checkpoint 和固定输入。下文 Shared-W4 同权重对照使用单独的 [Shared-W4 运行入口](benchmark/external_engines/run_shared_mini.py) 和 [三引擎验收脚本](experiments/token_rush_ordinary_inference/run_gpu.sh)。

## 推理优化

### 同一张 5090 上，和 vLLM、SGLang 相比

三套引擎加载同一份公共 Shared-W4 AWQ g128 权重，使用 BF16 KV、相同输入 ID，各生成 256 个 token。关闭前缀缓存，每档每引擎运行三次，表中取中位数。Decode 取 CPU 收到第 33 至第 240 个输出之间的 207 个间隔。首 token 和完整请求单独计时。

| 输入 token | 引擎 | Decode 速率 ↑（tok/s） | 每 token 延迟 ↓（ms） | 首 token ↓（ms） | 完整请求 ↓（s） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | **Mini Engine** | **90.91** | **11.00** | 766.72 | 3.57 |
| 128 | vLLM 0.34.0 | 77.54 | 12.90 | 108.35 | 3.39 |
| 128 | SGLang 0.5.23 | 89.72 | 11.15 | **57.12** | **2.90** |
| 2048 | **Mini Engine** | **90.85** | **11.01** | 11,943.54 | 14.77 |
| 2048 | vLLM 0.34.0 | 77.21 | 12.95 | **482.13** | 3.78 |
| 2048 | SGLang 0.5.23 | 89.17 | 11.21 | 498.25 | **3.36** |

Mini 的稳态每 token 延迟在两档分别比 vLLM 低 **14.71% / 15.02%**，比 SGLang 低 **1.31% / 1.85%**。首 token 仍是 Mini 最大的差距。2048-token 输入要等 11.94 秒才开始输出，因此即使后续每步更快，生成完 256 个 token 仍需 14.77 秒。上述数字只覆盖单请求。[逐次计时与输出速率](results/shared_w4/20261130_token_rush_ordinary_inference/comparison.json)

128-token 输入下，三套引擎每次都生成了相同的 256 个 token。2048-token 输入下，Mini 与 vLLM 仍全部一致。SGLang 三次分别从第 47、21、21 个输出开始分叉，长档耗时对应各自实际生成的续文。SGLang 使用了适配 96 列 GDN 投影的 Marlin 补齐逻辑。[SGLang 原始输出](results/shared_w4/20261130_token_rush_ordinary_inference/sglang.json) · [Marlin 适配](results/shared_w4/20261129_decode_same_batch/sglang_pad.py)

### 瓶颈怎样转移

![推理优化框图。从 CUDA Graph、INT4 GEMV 和分页 Attention，到算子融合、GDN 原地更新、整机验证和 Prefill 实验。](assets/readme/inference-bottlenecks.png)

### Decode 怎样从 51.31 提升到 90.85 tok/s

![同权重下六个版本的稳态 Decode 速率。128-token 输入从 61.34 提升至 90.91 tok/s，2048-token 输入从 51.31 提升至 90.85 tok/s。](assets/readme/decode-progress.png)

图中每行是一个完整版本，使用同一组输入和计时窗口。相邻版本包含多项改动。我们沿用 Token Rush 的做法，从 GPU 时间线选目标，再单独开关候选实现，测它对整机每 token 延迟的影响。[Token Rush](https://github.com/zyhector/token-rush)

| 时间线上看到什么 | 改了什么 | RTX 5090 实测 |
| --- | --- | --- |
| 2048-token 基线的 128 次 MLP Gate/Up 与 Down GEMV 每步累计 7.54 ms | 按投影形状选择 INT4 权重布局。对 64 个 Down 投影，每次 32 位读取处理相邻两组，保持累加顺序 | 固定 Down 循环后，短、长输入的整机每 token 延迟分别下降 1.10%、1.23%。[投影基线](results/shared_w4/20261128_raw_decode_baseline/SUMMARY.md) · [Down 配对](results/shared_w4/20261129_decode_mlp_schedule/SUMMARY.md) |
| 长输入下，16 层 SDPA 每步累计 2.66 ms | 长档用 Paged K8 直接读分页 KV，保留尾块归一化的舍入顺序。短档沿用变长 SDPA | 长档从 14.21 降至 12.52 ms/token，4/4 对更快。短档两路相同，约 12.44 ms/token。[K8 配对与逐步 logits](results/shared_w4/20261129_decode_paged_k8_tail/SUMMARY.md) |
| 48 层 GDN 的卷积前后反复转换 QKV/Z、展开 Q/K 头 | 在卷积更新中完成转换，直接写出递归计算需要的布局 | 短、长档整机每 token 延迟分别下降 1.41%、1.45%，各 6/6 对更快。[GDN 卷积与布局](results/shared_w4/20261129_decode_gdn_conv_pack/SUMMARY.md) |
| 短档每步的 Q/K 准备有 192 个 GPU 节点，累计 214 µs | 把平方归约、RMSNorm 和旋转位置编码合进一个准备 kernel，并复现原来的浮点归约顺序 | 16 层准备耗时从 211.57 降至 20.67 µs。整机短、长档每 token 延迟分别下降 2.34%、2.27%。[Q/K 数值与计时](results/shared_w4/20261129_decode_attention_exact_norm/SUMMARY.md) |
| Q/K 已经就绪，每步仍单独写 32 次 K/V。长档 Attention 归约后还要另外执行门控 | 准备好的 K/V 直接写入 GPU 给出的物理槽位，长档在 K8 归约写出时完成 sigmoid 和乘法 | 移除 32 个 KV 写入节点，直写单项让短、长档延迟分别下降 0.648%、0.675%。长档门控另移除 32 个节点，单项配对降幅 0.51%。[分页直写](results/shared_w4/20261130_attention_direct_paged_kv/SUMMARY.md) · [门控融合](results/shared_w4/20261130_attention_paged_gate/SUMMARY.md) |
| GDN 每层更新后都要复制一份 3 MiB 的 FP32 递归状态 | 每个线程块独占一段状态，允许同一个 FLA kernel 读写原地址 | 每步移除 48 次设备内复制，共 144 MiB。短、长档每 token 延迟分别下降 1.69%、1.35%。[状态地址与 GPU 时间线](results/shared_w4/20261130_gdn_inplace_state/SUMMARY.md) |

最后将 **KV 直写、K8 门控和 GDN 原地写回** 一起开关，短档从 **11.2505 降至 11.0114 ms/token**，长档从 **11.2967 降至 10.9941 ms/token**。按每对请求计算，中位降幅为 **2.31% / 2.66%**，两档共 12/12 对更快。510 步全词表 BF16 logits 全部有限且逐位一致。24 次计时请求各执行 255 次 Graph Replay，INT4 Reference 调用为零，请求结束后 KV、GDN 槽位和活动 Graph Session 均已释放。[六组交替配对与正确性](results/shared_w4/20261130_token_rush_ordinary_inference/mini-pairs.json)

### 哪些尝试没有进入对比配置

- **Split-K GEMV。** 三种投影布局原本每次都能发出 5120 个线程块。进一步切分 K 会写出 FP32 部分和，再读回归约。六种配置共 36 对全部变慢，各配置退化 3.36%–42.69%，保留原 GEMV。[三种布局的配对结果](results/shared_w4/20261130_split_k_residual/SUMMARY.md)
- **Tensor Core Prefill。** 对部分投影临时展开 INT4 权重后执行 BF16 GEMM，在独立的 128-token 测试中将首 token 从 742.31 降至 265.92 ms。42 对自由生成的输出都相同，固定续文逐步检查时有 139/140 步的 Argmax 相同。该路径保留为可选项，首页三引擎对比使用原有序 GEMM。[逐步误差与首 token 计时](results/shared_w4/20261130_tensor_core_prefill_route/SUMMARY.md)

### 复算三引擎对比

在仓库根目录运行下面的命令，即可从已保存的逐 token 时间戳重算表中数值，只需 Python 3。

```bash
python3 experiments/token_rush_ordinary_inference/analyze.py \
  results/shared_w4/20261130_token_rush_ordinary_inference
```
