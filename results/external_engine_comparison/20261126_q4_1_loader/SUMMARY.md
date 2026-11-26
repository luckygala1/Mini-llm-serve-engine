# Q4_1 权重解码与框架加载入口检查

在 RTX 5090 开发机上使用 CPU 和 gguf 0.19.0 官方 wheel。源 checkpoint index SHA256 与上一轮一致。每份矩阵选中间行，另外覆盖所有 FP16 分组参数发生变化的行。编码时将 g128 的 scale/min 复制到四个 32 权重块，重排高低半字节。用官方 Q4_1.dequantize_blocks 读取真实字节。

401 个矩阵，共检查 2,956,288 个解码值。相对于采用 FP16 参数后的目标公式全部相等。相对于原 BF16 scale/min，31,956 个值变化，最大绝对差 4.470348358154297e-7。全量元数据筛选加上受影响行全覆盖，变化总数与前一轮独立计算相同。本次没有生成完整 GGUF 文件。

## 加载路径

实际 config 为 Qwen3_5ForConditionalGeneration、model_type=qwen3_5，带 vision_config。将固定提交中 SGLang GGUFModelLoader 的 _get_gguf_weights_map 方法独立运行，保留其原始代码和架构注册表，传入来自真实文件的配置字段。原配置返回 Unknown gguf model_type: qwen3_5，文本子配置返回 Unknown gguf model_type: qwen3_5_text。gguf 的名称为 qwen35。这次失败发生在构建张量映射之前。此次是隔离的方法调用，没有启动 SGLang 服务。[固定版本加载器](https://github.com/sgl-project/sglang/blob/e49df2e59890c0f5a5ce2c19416a9a404c0343ca/python/sglang/srt/model_loader/loader.py)

vLLM 官方 GGUF 插件在源码中注册 Qwen3.5 专用适配器。如果修补后的配置保留视觉部分，插件还要求 mmproj；仅检查源码，未验证服务器或完整权重加载。[固定版本适配器](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/weights_adapter/qwen3_5.py)

当前证据支持 Q4_1 张量重排，但不支持将这一格式直接作为三引擎基准。更合适的下一步是对两个框架均原生支持的标准 W4 产物验证首个请求，再让 Mini Engine 导入同一组解码权重。若该产物与现有 MSE checkpoint 不同，应先对照生成质量。未采集外部 TTFT、TPOT 或吞吐。

## 复核

sources.json 固定了 SGLang 文件、GGUF wheel 和脚本哈希。将 gguf 0.19.0 wheel 加到 PYTHONPATH；在独立目录按 sglang/srt/model_loader/gguf_name_maps.py 放入同一提交中的注册表。用量化环境执行 benchmark/comparisons/probe_q4_1.py，依次传入原始模型目录、量化 checkpoint、固定提交的 loader.py、新 JSON 路径。探测只覆盖实际到达的架构识别分支。
