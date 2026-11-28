# RTX 5090 · GDN W4 原 lane 权重布局

基线 `21c9a315b014201b143f8acbde4a3d16aece7616` 对应的 Shared-W4 精确路径，权重 SHA256 见 `gdn.json`。PyTorch 2.13.0+cu132、RTX 5090 SM120。[长档 32 次 Replay 时间线](../20261128_decode_compact_kv/SUMMARY.md)显示 GDN QKV 每步 48 次 GEMV、1.198 ms，Z 投影同样走 W4，GDN out 与同形状 Attention 输出投影共用一个符号组。本轮定向测试仅取 GDN 三类实际矩阵。

每类轮换九份权重，CUDA Graph 内每份调用两次，12 轮轮换变体顺序。每轮每臂 12 次 Replay，使用 CUDA Event。分别验证九份权重的 FP32/BF16 位模式，并更换输入验证 Graph Replay。所有变体通过位模式检查。候选在每个 g128 内重排两个半区的字节，使每个 lane 用一次对齐读取，原 lane 对应的 K 元素和累加顺序一致。对称版本用已验证的 `minimum == -8 * scale`，双行版本共用 activation。

| 角色与矩阵 | W4 中位 | lane 重排 | lane 重排 + 对称 | lane 双行 |
|---|---:|---:|---:|---:|
| QKV 10240 × 5120 | 23.830 µs | 22.933 µs | 20.411 µs | **19.140 µs** |
| Z 6144 × 5120 | 14.118 µs | 15.142 µs | 12.743 µs | **12.712 µs** |
| Out 5120 × 6144 | 14.131 µs | 14.502 µs | **12.771 µs** | 13.789 µs |

每组最优方案的配对中位降幅分别为 **19.72%、10.01%、9.68%**，各 12/12 更快。Z、Out 只做 lane 重排时分别退化 7.24%、2.67%。性能依据来自真实 GEMV CUDA Event，随后在同权重完整模型上做了独立配对。若三类都采用各自最优方案，按微基准估算的单算子节省总量约为 0.36 ms/Decode 步。这个估算采用每类各 48 次调用，实际端到端 TPOT 需独立测定。

复现时对基线的 `int4_gemv_group128.cu` 应用 `candidate.patch`，把输出命名为 `gdn_lane_pack.cu`，与 `gdn_probe.py` 同目录运行。设置 `TORCH_CUDA_ARCH_LIST=12.0` 并选择隔离扩展缓存。原始 JSON 包含每轮数据、精度、CUDA 源码与二进制 SHA256，编译资源信息保留在 `build.log`。

## 27B 完整模型稳态 Decode 配对

在 RTX 5090 上，同一进程加载一次公共 27B AWQ 模型。两臂采用正式短桶变长 SDPA、长桶 Compact KV 及相同其他算子，每档四组 AB/BA 配对。两臂均保留相同原始权重和额外打包缓冲区。TPOT 用 CPU 可见输出 #33 到 #240 的 207 步，排除 Prefill、Graph Capture、预热和逐步诊断。

| Prompt | 基线 TPOT | 候选 TPOT | 配对中位降幅 | 候选更快 | Mini 候选 | vLLM 历史 | SGLang 历史 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 token | 14.3140 ms | 14.0077 ms | 2.078% | 4/4 | 71.39 tok/s | 78.00 tok/s | 89.75 tok/s |
| 2048 token | 16.8261 ms | 16.4862 ms | 2.020% | 4/4 | 60.66 tok/s | 77.56 tok/s | 89.22 tok/s |

- 128 输入四组配对降幅 2.073%、2.286%、2.084%、1.928%。
- 2048 输入四组配对降幅 1.822%、2.327%、2.056%、1.985%。

两档 78 份逐步诊断 logits 全部有限且逐位一致，最大绝对误差为 0。16 次正式请求各生成 256 个 Token，与历史 Mini/vLLM 序列一致。每次 255 Replay、1 Reuse，Eager 调用来自 Prefill。验证脚本同时检查了资源回收及 Reference Linear 调用计数。

外部引擎列来自同权重、同 Prompt 和同计时窗口的历史独立运行。SGLang 对照中，短档全部一致，长档在第 21 个输出首次分叉。

整机原型额外保留 2,768,240,640 字节（2.58 GiB）打包权重。两臂承担相同缓冲区占用，独立进程没有测量增量峰值显存。量化布局只通过实验脚本替换 GDN 投影，正式引擎入口未启用。原始数据和复现脚本见 `model.json`、`model.log`、`gdn_model.py`。

复现使用 `21c9a315b014201b143f8acbde4a3d16aece7616` 的引擎代码，将 `benchmark/external_engines` 和 `../20261128_raw_decode_baseline` 加入 `PYTHONPATH`。传入同一公共模型目录、原始 Prompt artifact、历史 `mini.json`、本目录的 `gdn.json`、微基准编译的扩展和一个新输出路径。下一轮正式接入的约束是让 Prefill 和 Decode 共享一份打包权重，并分别核对两条计算路径的精度和时延。
