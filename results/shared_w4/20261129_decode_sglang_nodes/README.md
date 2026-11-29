# RTX 5090 · Mini/SGLang 短档稳态 Decode 节点对照

同权重正式计时在 128-token 输入下得到 12.406 ms/token（Mini）和 11.147 ms/token（SGLang 0.5.23）。该档两引擎各次运行的 256 个输出全相同。新驱动在原环境依次加载两个引擎，复用原模型、AWQ 适配、Prompt 和单请求配置，各捕获输出 #34–#65 的 32 次 CUDA Graph Replay。此处只测短档节点，正式 TPOT 沿用无 profiler 的同批次数据。 [正式计时和原始数据](../20261129_decode_paged_k8_integrated/SUMMARY.md)

SGLang 驱动先完整预热同一个 Prompt，再通过原生 profiling API 从 scheduler forward 290 开始、322 结束采集。worker 只在前后边界打印 forward、Decode 序号和 batch size。脚本拒绝未对齐的窗口、输出差异或实际 Graph Replay 数量变化。Mini 驱动沿用 K8 短档的原路径，在 CPU 已收到输出 #33 后调用 CUDA Profiler API。节点统计分别覆盖 Graph 内、Graph 外、GPU 忙时间并集和各节点组。保留未知 kernel 的原始符号、网格和时间。 [SGLang v0.5.23 Python API](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/entrypoints/engine.py) · [SGLang v0.5.23 worker 捕获边界](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler_components/profiler_manager.py)

在包含本目录及其它已归档脚本的独立工作区，从已完成的 K8 验收路径复用扩展和模型。

```bash
bash run_gpu.sh INTEGRATED_K8_DIRECTORY MODEL_DIRECTORY MINI_PYTHON SGLANG_PYTHON NEW_OUTPUT_DIR
```

新路径输出两份原始 Nsight 报告、SQLite、哈希、执行日志、节点分组和 `comparison.json`。源码只涉及实验工具。实机数据和归因见 [采样报告](SUMMARY.md)。
