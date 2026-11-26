# 三引擎共用 W4 候选的张量清单

检查了固定版本的 config 和 safetensors 文件头。发布者标记原模型为 Qwen3.8-27B。496 个压缩投影的 packed 和 scale 形状均满足 g128，每份 scale 为 BF16。LM Head 保留 BF16。完整文件的 SHA 来自发布清单，本次只读取了文件头。

与当前 401 个 INT4 Linear 的实验相比，此候选额外量化了 48 层 GDN 的 in_proj_a 和 in_proj_b（96 个矩阵），并将 LM Head 保留为稠密权重。两套权重直接分给不同引擎会同时改变计算负载与数值。三方同权重对照需要让 Mini 也按这份清单加载所有量化和稠密张量，再检查相同 prompt 的 logits。当前没有三引擎 TPOT 数据。

[发布者固定版本](https://huggingface.co/abihsoro/Qwen3.8-27B-AWQ-INT4/tree/f2e0cac39907e7b1ed7fdb210363dd33cc18f993)
