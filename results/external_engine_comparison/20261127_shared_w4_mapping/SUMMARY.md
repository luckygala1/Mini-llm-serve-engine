# 三引擎同权重对照 · 张量映射与真实 INT4 行校验

候选固定为 abihsoro/Qwen3.8-27B-AWQ-INT4 的 f2e0cac39907e7b1ed7fdb210363dd33cc18f993。将 config 用于构造 Mini 的真实 meta 模型，逐个核对 safetensors 文件头中所有参数的名称、类型和形状。496 个压缩 Linear、355 个稠密参数合计覆盖全部 1843 个张量键。稠密 LM Head 以及 96 个量化 GDN 小投影均被计入。

RTX 5090 开发机从镜像获得匹配的文件头，并读取第 0 层 MLP down 第一行的量化码、scale 和原矩阵形状。从 Hugging Face 官方固定版本独立读取这三段，SHA256 与开发机全部一致。对每个 int32 中 8 个低位优先的有偏码，发布格式的权重计算为 (码−8)×scale。将相同原始字节交由 Mini 的半字节解释，并把 minimum 设为 BF16 的 −8×scale。逐个检查实际 136 组、17,408 个权重，涵盖全部 16 个码值，最大绝对误差为 0。这是一行权重的值验证和全文件的结构验证。

没有把原 401 个 INT4 Linear 模型的成绩用于公共权重对照。目前没有共享 checkpoint 下 vLLM、SGLang 与 Mini 三方的实测结果。权重、tokenizer 及第三方二进制文件未归档到 GitHub。

[发布版本](https://huggingface.co/abihsoro/Qwen3.8-27B-AWQ-INT4/tree/f2e0cac39907e7b1ed7fdb210363dd33cc18f993) · [vLLM 的有偏 INT4 码解包实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_embedding.py)
