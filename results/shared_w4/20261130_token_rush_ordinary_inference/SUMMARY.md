# RTX 5090 · 普通推理冻结验收

GitHub `main` 审查基线为 `941660459b8053ec5839afe021fc3fc56056ea00`，实测冻结源码 `16583752697a9d785a6ba03149d5c373fdb9a61c`。RTX 5090，SM120，驱动 610.57.04。Mini 使用 PyTorch 2.13.0+cu132，vLLM 0.34.0，SGLang 0.5.23。公共 Shared-W4 AWQ 模型 SHA256 为 `c99b7605df7431d56d1917c4e8487e62d2dad4e00d839fac2dc01beb7dcbbe91`，配置摘要和固定输入已归档。Mini 加载了 496 个量化 Linear，使用 BF16 Paged KV、48 层 GDN、16 层 Attention。

稳定组合启用物理 KV 直写、长档 Paged K8 门控融合和已核验 FLA 原地回写，Prefill 保持原有序 GEMM。34 项真实 CUDA 测试通过、0 跳过。独立常规 CLI 复验也通过。打开 Tensor Core upper-half 策略和三个 Decode 开关后，128-token 输入的七次试运行均输出同一组 20 个 Token，各 19 次 Replay，包括 1 次带有限性检查的诊断。Tensor Core 资格模块数为 264。原始输出见 [CLI Smoke](cli-smoke.json)。

## Mini 内部组合 A/B

对照为相同最新源码的三项 Decode 开关关闭，使用相同模型、种子输入、Block 契约及固定输出数。各长度六组 AB/BA，稳态 TPOT 采用第 33–240 个 CPU 可见输出之间的 207 个间隔。校验时每路独立生成、各自拥有 KV/GDN 和 Graph 池。

| 输入 | 控制 TPOT | 组合 TPOT | 配对降幅 | 更快 | 控制 → 组合 TTFT | 控制 → 组合 E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 11.2505 ms | 11.0114 ms | 2.31% | 6/6 | 762.15 → 768.66 ms | 3630.63 → 3581.75 ms |
| 2048 | 11.2967 ms | 10.9941 ms | 2.66% | 6/6 | 11973.37 → 11943.35 ms | 14851.70 → 14748.12 ms |

共 510 步全量 BF16 Decode logits 有限且逐位一致。24 个正式请求每次 255 Replay、1 复用，输出全部一致，INT4 Reference 为 0，KV/GDN/活动 Graph 均按检查释放。双臂整模型 PyTorch allocated 峰值 19.78 GiB。上述延迟来自无 profiler 批次。[六组原始配对和逐步数值](mini-pairs.json)

## 同卡三引擎对照

同一张 5090 顺序执行，输入 Token IDs、权重、BF16 KV、单请求 Greedy 和 256 个输出一致，关闭前缀缓存。每档每引擎三次，Mini 使用冻结脚本预定的前三个候选样本。保持原 vLLM 接口和 SGLang Marlin N96 兼容适配。各指标包含所在引擎接口的 CPU 交付时间，模型加载、Tokenizer 和 HTTP 服务时间不在内。

| 输入 | 引擎 | 稳态 TPOT | 输出速率 | TTFT | E2E |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | mini | 10.9997 ms | 90.91 tok/s | 766.72 ms | 3571.52 ms |
| 128 | vllm | 12.8972 ms | 77.54 tok/s | 108.35 ms | 3389.92 ms |
| 128 | sglang | 11.1453 ms | 89.72 tok/s | 57.12 ms | 2898.90 ms |
| 2048 | mini | 11.0068 ms | 90.85 tok/s | 11943.54 ms | 14770.64 ms |
| 2048 | vllm | 12.9525 ms | 77.21 tok/s | 482.13 ms | 3784.11 ms |
| 2048 | sglang | 11.2142 ms | 89.17 tok/s | 498.25 ms | 3357.12 ms |

128-token 档的 Mini TPOT 相对 vLLM 中位数变化 -14.71%，相对 SGLang 中位数变化 -1.31%。三引擎的 256 个输出 Token IDs 在所有正式样本中一致。

2048-token 档的 Mini TPOT 相对 vLLM 中位数变化 -15.02%，相对 SGLang 中位数变化 -1.85%。vllm 三次输出均与 Mini 一致。sglang 与 Mini 的三次首个分叉位置为 47、21、21。

固定稳定配置的 Mini 全请求 E2E 在两档都高于 vLLM 和 SGLang，TTFT 是主要差距。Tensor Core Prefill 单独记录，不纳入表中。

[跨引擎复算与 TTFT/E2E](comparison.json) · [Mini 原始时间戳](mini.json) · [vLLM 原始时间戳](vllm.json) · [SGLang 原始时间戳](sglang.json)

## 证据与适用范围

该冻结覆盖所测两档单请求、普通 Greedy Decode。各阶段 Nsight Kernel 与 memcpy 节点、实机配置、原始 SHA256 和源代码见 [Token Rush 路线与复现实验](../../../docs/experiments/TOKEN_RUSH_ORDINARY_INFERENCE.md)。原 Nsight 二进制保留在各报告记录的 5090 路径。Tensor Core Prefill 的独立 TTFT 收益和 Math logits 离群数值一并保留。Split-K 未进入运行配置。FP8 KV 和随机采样 Graph 的容量计算及待验证接口也在路线文档中。
