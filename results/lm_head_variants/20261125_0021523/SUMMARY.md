# 真实全词表 LM Head 的三路 GPU 计时

版本 00215230d778f05170b0ef72671b0597691f14e9，NVIDIA GeForce RTX 5090，PyTorch 2.13.0+cu132，CUDA 13.2。从已有 GPTQ+MSE checkpoint 单独读取 lm_head 的 qweight、scale、min，形状 248320×5120。三路共享同一组权重和输入。Checkpoint index SHA256 为 11b031f8ca1654b9e93a89bcafa7ff56beffd6937293898b8984af5561fdd5b7；实际二进制哈希见 extensions.txt。

已有节点采集显示单次全词表投影约占 1.07 ms。此前仅对比 warp_reduce 与 W4，完整引擎五轮中有两轮未获益。本轮加入连续向量读取，并让三种后端在一轮中依次出现，六种顺序各用两次。CUDA Event 测量 Graph 中投影加 FP32→BF16 转换，每张 Graph 包含四次调用、每轮回放八次。使用相同固定权重重复回放，三个固定随机隐藏向量用于数值检查，未加载其余模型。

| 后端 | 中位 µs | 相对 warp_reduce 配对中位比 | 更快轮数 |
|---|---:|---:|---:|
| gemv_warp_reduce | 1017.376 | 1.0000 | 基线 |
| gemv_group128_w4 | 586.624 | 1.7292 | 12/12 |
| gemv_group128_vec4 | 528.064 | 1.9259 | 12/12 |

普通 W4 / vec4 的配对中位比 1.1114，vec4 更快 12/12 轮。

三次输入的全行 FP32 对照与抽样 CPU FP64 检查均通过。下表给出 BF16 输出相对 warp_reduce 的实际差异。

| 隐藏输入 | 后端 | 首选 token | 不同元素数 | 最大绝对差 |
|---:|---|---:|---:|---:|
| 1 | gemv_warp_reduce | 84348 | 0 | 0 |
| 1 | gemv_group128_w4 | 84348 | 25 | 0.00195312 |
| 1 | gemv_group128_vec4 | 84348 | 25 | 0.00390625 |
| 2 | gemv_warp_reduce | 58201 | 0 | 0 |
| 2 | gemv_group128_w4 | 58201 | 25 | 0.000488281 |
| 2 | gemv_group128_vec4 | 58201 | 32 | 0.00195312 |
| 3 | gemv_warp_reduce | 106588 | 0 | 0 |
| 3 | gemv_group128_w4 | 106588 | 33 | 0.00390625 |
| 3 | gemv_group128_vec4 | 106588 | 26 | 0.00390625 |

正式计时以第三个输入固定回放；合成隐藏向量不能代表长序列生成质量，完整引擎 TPOT 仍需独立配对。复现：python benchmark/benchmark_lm_head_variants.py CHECKPOINT NEW_OUTPUT.json。

下一步以 decoder_mlp_vec4 为引擎基线，只将唯一 LM Head 从 warp_reduce 切换为 vec4。十二轮均支持选择 vec4，能保留多少约 0.49 ms 的算子差距需由完整引擎实测。
