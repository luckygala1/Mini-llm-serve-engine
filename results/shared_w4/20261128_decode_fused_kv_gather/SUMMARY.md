# RTX 5090 · 直接收集 KV，保留原 SDPA 的 Decode 路径

基线代码 `b06c808219c30ad6053389621c6ea30bc8edf05e` 的 Shared-W4 解码，包含对称 Vec4 和堆叠 GDN a/b。在先前 2048 输入的 32 次 Graph Replay 中，SDPA 每步合计 2.657 ms。同一时间线另有独立的 KV gather、mask 和重复 GQA KV 头的拷贝。先前直接实现分块 softmax 的实验有效缩短了 TPOT，但长档出现 BF16 logit 分叉。本轮保持现有 PyTorch masked SDPA，只改变 K/V 输入和 mask 的物化。

一个 Triton kernel 根据设备上的 Block Table 和有效长度，直接将物理页写到 SDPA 所用的 contiguous GQA 布局，同时建立 mask。无效位置写入零，不读取未分配页，不做 CPU 标量回传。KV 写入、Prefill、SDPA 的 dtype、布局、mask 语义保持原执行路径。

## 单层 GPU 对照

在模型的 24 Q 头、4 KV 头、D=256、page=16 形状上 Capture。更换 Q/K/V、物理页序与有效长度后检查 Replay，未使用物理页及部分尾页以 NaN 填充。两档各测三个长度，全部有限、逐位一致，KV 写入也逐位相同。每档 10 对交替顺序，CUDA Event 各测 100 次 Replay。

| Graph 容量与实际长度 | 原 Attention | 融合 KV gather | 配对降幅 |
|---|---:|---:|---:|
| 24 块，有效 367 | 63.57 µs | 41.19 µs | 35.20%（10/10） |
| 144 块，有效 2201 | 262.60 µs | 193.39 µs | 26.35%（10/10） |

## 27B 稳态 Decode

用同一已加载模型和两个独立 KV/GDN/Graph 池，保留对称 GEMV、GDN a/b 堆叠和原 SDPA。两档各四组交替 AB/BA。每组各生成 256 Token，计第 33 至 240 个输出，排除 Prefill、首次 Capture 和诊断。本轮所有 256-token 序列与已归档原 Mini 一致。128、2048 各 39 步诊断 logits 均有限且逐位相同。正式请求 0 Capture、1 Reuse、255 Replay，没有 Decode 回退，零 INT4 Reference，资源都回收。

| 输入 | 原 TPOT | 融合 KV gather TPOT | 配对降幅 | 新 Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|
| 128 Token | 15.7750 ms | 15.5673 ms | 1.28%（4/4） | 64.24 / 78.00 / 89.75 tok/s |
| 2048 Token | 19.0259 ms | 18.0882 ms | 5.04%（4/4） | 55.28 / 77.56 / 89.22 tok/s |

配对降幅范围短档 1.16% 至 3.99%，长档 4.36% 至 5.13%。vLLM 和 SGLang 取前次同权重、同输入和同计时边界的独立结果。SGLang 长档续文有分叉。相对 vLLM 的长档 TPOT 仍约 1.40 倍。以上增量只归因于本轮 KV gather A/B。

脚本需与已归档 `raw_decode.py`、Shared-W4 loader 和两项优化后的代码配合。正式时间记录在 `model.json`，单层旧路径与实验类在 `gather_micro.py` 和 `paged_gather.py`。当前生产开关只面向 Shared-W4 的已验形状。

正式 `--fused-kv-gather` 和默认入口分开。只对 SM120 上已测的 24/4/256、16-token page 使用融合路径。在 RPC、Scheduler 和 Graph 代码中无需增加同步。正式模块重新运行了六个 GPU Graph Replay 正确性样本，全部与原版逐位一致。真实 CLI 同时启用三项开关，五个预热后请求每次 0 Capture、1 Reuse、19 Replay，输出一致。正式入口的短 CLI 用于路由验收，性能采用独立整机配对。
