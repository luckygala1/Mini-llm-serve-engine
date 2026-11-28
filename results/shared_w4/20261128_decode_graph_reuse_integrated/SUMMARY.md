# RTX 5090 · 跨请求复用 Decode CUDA Graph

单请求 Decode 原先在每个请求的第一次 Decode 重新预热并 Capture。同权重原型把这段延迟定位为一次性开销。本轮将复用接入 HybridModelRunner，保留正常的 Prefill、KV Block 和 GDN 槽位分配。请求完成后释放其 KV/GDN，并缓存已排空的 Graph。下个请求完成 Prefill 后，只有槽位、缓存地址、Graph 配置及 CUDA stream 匹配才重新绑定，同时重置 Block Table staging 和 GPU feedback。不同 stream 通过 CUDA Event 衔接释放后的槽位清零。复用默认关闭，仅支持单槽位。替换权重、模型缓冲区或 Graph 配置前应按 README 清理缓存。

## RTX 5090 验收

基础源码为 `508e61e35108f5480bb85486df2b0e574377e282`，上机源码与脚本包 SHA256 为 `a4682cc970da7f728486550c1eb58086983808ffba92d0b99d5ca100e4a6e76b`。PyTorch 2.13.0+cu132，NVIDIA GeForce RTX 5090。公共 27B AWQ 权重和配置的 SHA256 见 `result.json`。成功加载 496 个 packed INT4 Linear。RTX 5090 上 Decode Graph、Decode Window、Engine 和 Graph Paged Attention 测试 **42 项通过、0 项跳过**。

三种 Prompt 共 60 份逐步 logits 全部有限且逐位相同，20 个 greedy 输出 Token ID 在每组对照中均一致。复用请求每次 0 Capture、1 Reuse、19 Replay、1 次正常 Eager Prefill，INT4 Reference 调用为 0。每个请求结束后检查 KV Block、GDN 槽位和活跃 Graph Session 均已释放。CLI 独立验收使用标量 Prefill 路由 `ordered_prefill_gdn_ab`，先单独 Capture 一次，然后五次请求全部满足相同计数和固定 Prompt 输出，稳态 TPOT 中位 16.01 ms。

## 六组正式整机配对

两套 Runner 共享一份模型，各有独立缓存池。两侧采用相同路由，128 Token 启用此前验证的 MLP 和后半段 GDN Tensor Core 实验路径。每种 Prompt 两组配对，交替改变运行顺序。两侧都执行完整 Prefill 和 20 Token 生成。预热和数值诊断独立运行。表中为各路径中位延迟，右列按各配对请求独立计算后取中位数。

| 测量项 | 每请求 Capture | 单槽复用 | 配对延迟降低 | 复用更快 |
|---|---:|---:|---:|---:|
| 首次 Decode | 150.61 ms | 16.50 ms | 88.99% | 6/6 |
| 稳态 TPOT，跳过首次 Decode | 16.29 ms | 16.22 ms | 0.51% | 4/6 |
| 完整请求 | 913.77 ms | 793.07 ms | 13.21% | 6/6 |
| 49 Token Prompt，完整请求 | 913.77 ms | 793.07 ms | 13.21% | 2/2 |
| 97 Token Prompt，完整请求 | 1155.74 ms | 1024.25 ms | 11.37% | 2/2 |
| 128 Token 固定 Prompt，完整请求 | 721.62 ms | 580.99 ms | 19.21% | 2/2 |

请求收益集中在首次 Decode。稳态 TPOT 在 97 Token 组反向波动，现有样本无法确立稳态收益。双 Runner 的显存结果同时包含两套缓存池和驻留 Graph。未单独测量部署时保留 Graph 的显存成本。

128 Token 条件下，历史 vLLM 同权重、同 Prompt、同输出请求中位数为 322.27 ms。Mini 当前中位 580.99 ms，仍约为其 1.80 倍。这组跨批次对照只用于定位差距，Mini 样本为两组。SGLang 此前在同权重的 N=96 Marlin 重排失败，仍缺有效性能数据。49/97 Token 条件下，复用后 TTFT 分别占请求中位数约 61% 和 70%。下一轮优先定位这两档 Prefill 的热点，验证已有 Tensor Core 路径能否覆盖，并按逐步 logits 和配对 TTFT 验收。

原始日志为 `run.log`、`tests.log`、`cli.log`。逐请求记录为 `result.json` 和 `cli.json`。在本目录运行 `python analyze.py` 可基于 `result.json` 与已归档同权重基线重算 `comparison.json`。
