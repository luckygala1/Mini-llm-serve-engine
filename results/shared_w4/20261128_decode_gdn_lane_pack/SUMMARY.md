# RTX 5090 · GDN W4 原 lane 权重布局

基线 `21c9a315b014201b143f8acbde4a3d16aece7616` 对应的 Shared-W4 精确路径，权重 SHA256 见 `gdn.json`。PyTorch 2.13.0+cu132、RTX 5090 SM120。[长档 32 次 Replay 时间线](../20261128_decode_compact_kv/SUMMARY.md)显示 GDN QKV 每步 48 次 GEMV、1.198 ms，Z 投影同样走 W4，GDN out 与同形状 Attention 输出投影共用一个符号组。本轮定向测试仅取 GDN 三类实际矩阵。

每类轮换九份权重，CUDA Graph 内每份调用两次，12 轮轮换变体顺序。每轮每臂 12 次 Replay，使用 CUDA Event。分别验证九份权重的 FP32/BF16 位模式，并更换输入验证 Graph Replay。所有变体通过位模式检查。候选在每个 g128 内重排两个半区的字节，使每个 lane 用一次对齐读取，原 lane 对应的 K 元素和累加顺序一致。对称版本用已验证的 `minimum == -8 * scale`，双行版本共用 activation。

| 角色与矩阵 | W4 中位 | lane 重排 | lane 重排 + 对称 | lane 双行 |
|---|---:|---:|---:|---:|
| QKV 10240 × 5120 | 23.830 µs | 22.933 µs | 20.411 µs | **19.140 µs** |
| Z 6144 × 5120 | 14.118 µs | 15.142 µs | 12.743 µs | **12.712 µs** |
| Out 5120 × 6144 | 14.131 µs | 14.502 µs | **12.771 µs** | 13.789 µs |

每组最优方案的配对中位降幅分别为 **19.72%、10.01%、9.68%**，各 12/12 更快。Z、Out 只做 lane 重排时分别退化 7.24%、2.67%。性能依据来自真实 GEMV CUDA Event，尚需整机配对验证。若三类都采用各自最优方案，按微基准估算的单算子节省总量约为 0.36 ms/Decode 步。这个估算采用每类各 48 次调用，实际端到端 TPOT 需独立测定。

复现时对基线的 `int4_gemv_group128.cu` 应用 `candidate.patch`，把输出命名为 `gdn_lane_pack.cu`，与 `gdn_probe.py` 同目录运行。设置 `TORCH_CUDA_ARCH_LIST=12.0` 并选择隔离扩展缓存。原始 JSON 包含每轮数据、精度、CUDA 源码与二进制 SHA256，编译资源信息保留在 `build.log`。
