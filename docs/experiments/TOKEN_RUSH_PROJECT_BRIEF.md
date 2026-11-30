# Mini-llm-serve-engine 投递与面试材料

## 简历表述

- 在 RTX 5090 上实现 27B INT4 混合 Attention/GDN 单请求 CUDA Graph Decode。用真实 Graph 节点定位分页 KV 写入与状态拷贝，融合 16 层 Attention 的 32 个写入节点，复用 FLA Kernel 原地更新 48 层 FP32 Recurrent State，移除每步 144 MiB 逻辑 D2D 拷贝。
- 以同卡、同 Shared-W4 权重和固定输出对照 vLLM 0.34.0 与 SGLang 0.5.23。冻结版 Mini 在 128/2048 输入分别实现 11.00/11.01 ms 稳态 TPOT，较 vLLM 低 14.71%/15.02%，较 SGLang 低 1.31%/1.85%。这是单请求 Decode 结果，外部引擎的完整请求延迟更低。
- 建立算子到整机的验收链。固定输入与输出长度，使用六组 AB/BA、实际 CUDA Graph Replay、全量 BF16 logits 逐位检查和独立 Nsight 捕获，并以同一卡、同权重和第 33–240 个 CPU 可见输出区间对照 vLLM 和 SGLang。
- 将按物理布局读取 INT4 权重的 Tensor Core Prefill 接入显式实验路由。128-token TTFT 从 742.31 降到 265.92 ms；在 7 档 42 对请求复算 Greedy 输出，并为 Teacher Forcing 的 logits 离群位置保留独立证据和回退路径。

## 面试要点

1. **为什么先做直接 KV 写入**。Nsight 中 16 层各有两次 `index_copy_`。准备 Kernel 已得到 BF16 K/V，读取 GPU 给出的真实物理 slot 后可写进原分配的分页地址。验证用非连续物理页、跨边界 Replay、逐位完整缓存对照和 27B 固定输入。减少 32 个实际 GPU 节点后，单项真实 TPOT 下降约 0.65%。
2. **如何避免状态 alias 竞态**。审查已安装的 FLA Kernel，CTA 独占一个 head 的 V 列区间，先读完整状态块再写同区间。将输入和输出状态指针指向同一预分配 Tensor。先验证单层 32 次 Replay 的 FP32 State 地址和内容，再用全模型逐位 logits 和 Nsight 拷贝节点作证。
3. **为何 Split-K 没进入配置**。现有三个真实投影已是 5120 CTA/次。更多 tile 并行度附带 FP32 partial 的读写与归约。隔离实验显示 epilogue 延迟上升，六个配置的完整投影组合都退化。保留原执行路由。
4. **怎样解释跨引擎结果**。持有同一个 W4 Checkpoint、Prompt IDs、输出长度、BF16 KV 和 Greedy，逐 token 记录 CPU 可见时刻。Decode TPOT 用去除启动扰动的固定窗口，TTFT 和完整请求 E2E 分别给出。SGLang 的 Marlin 兼容适配及生成分叉需跟随结果披露。
5. **Prefill 的取舍**。物理布局直读避免另存常驻权重，单次 BF16 临时矩阵最大 170 MiB。Tensor Core 路径实测大幅降低 TTFT，Teacher Forcing 还观察到全词表偏差。准确性严格的固定基线保留有序 GEMM，实验路径由显式策略选择。

各优先级数据、代码和复现实验见 [普通推理技术记录](TOKEN_RUSH_ORDINARY_INFERENCE.md)。
