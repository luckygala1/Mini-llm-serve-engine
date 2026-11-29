# RTX 5090 Shared-W4 的长 Decode V 四路入口验收

本次接入从 `3391fa5caf95c29fd8868980d2817a8731559c45` 已归档的整机 A/B 推进。实验的 96 份逐层 Q/K/V 输出和三份独立长输入的 509 份 Decode logits 均与 Compact KV 逐位一致。固定 2048-token Prompt 在整机 A/B 中的配对 TPOT 中位降幅为 4.34%。 [完整模型 A/B](../20261128_decode_attention_value_width/SUMMARY.md)

常规 Shared-W4 入口新增 `--split-attention-v`。开关依赖 `--compact-kv`。只有满足现有 BF16 SM120 实验形状及至少 2048 个 token 的固定 Decode bucket 才进入四路路径。使用既有 KV 写入、Triton gather 和原生 CUTLASS SDPA，Q/K 四路共享原存储，V 列以视图分块。测试同时覆盖较短 bucket 的原路径。

RTX 5090 定向回归 15 通过，0 跳过，其中 7 项实际运行 CUDA Graph 与 KV 路由测试。真实 Shared-W4 27B 验收使用固定 2048-token WikiText 输入、496 个 INT4 Linear、16 组 Attention QKV 和 48 组 GDN A/B 融合及打包 BF16 LM Head。130 块固定 bucket 使用四路拆分。6 次正式 CLI 请求各生成 20 个 token，均与同 checkpoint 的历史基线前缀一致。每次 19 Replay、16 次 Eager Prefill，后五次复用 Graph。INT4 Reference 为零，请求结束后 KV/GDN 和活跃 Graph 正常释放。

`cli.json` 的时间用于入口诊断。稳态性能采用独立的第 33 至 240 个 CPU 可见输出窗口和 256-token 请求。GPU 测试和环境原始日志及源码哈希附在同目录。
