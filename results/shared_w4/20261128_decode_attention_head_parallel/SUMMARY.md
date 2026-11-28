# RTX 5090 · 长档 Attention 的 Query 头并行

现有 Compact KV 分组已将物理 KV gather 缩到 4 个头，长档时间线中 gather 约 0.122 ms/步，CUTLASS SDPA 约 2.683 ms/步。旧 SDPA 网格为 1 × 4 × 1。原型保持现有 16-token 页和 4 份物理 K/V，在原生算子的 head 轴以零步长广播，将每个 KV 头的 6 个 Query 划分到 1、2、3 或 6 个逻辑头。原生算子仍使用 BF16 和现有 CUTLASS 路径。

在 RTX 5090、PyTorch 2.13.0+cu132 上从同公共 27B AWQ 权重、2048 输入、144 页 Replay 获取真实 Q/K/V，读取输出 #2、#16、#17、#25、#174、#175 的 16 层，共 96 份。实际 K/V 写回在每份样本核对。四个候选全部逐位匹配 Compact KV，并已独立 Capture 与 Replay。时延为 #25、#175 的首个 Attention 层，按轮转顺序十轮，每次 100 次 Replay，以 CUDA Event 测量。

| 原生 SDPA 布局 | #25 单层中位 | #175 单层中位 | #175 配对中位降幅 |
|---|---:|---:|---:|
| compact | 178.14 µs | 178.29 µs | 0.00% |
| broadcast_h1 | 174.04 µs | 174.05 µs | 2.37% |
| broadcast_h2 | 175.82 µs | 176.11 µs | 1.22% |
| broadcast_h3 | 174.60 µs | 174.54 µs | 2.10% |
| broadcast_h6 | 173.90 µs | 174.03 µs | 2.38% |

最快候选按 16 层粗估约 0.07 ms/步，低于当前长档独立整机测量的可见波动，因此本轮保留逐层结果。当前 ATen CUTLASS 入口没有暴露 Split-K 参数。测量使用基线 `a9002f9cd93218b9855b48172d39628f139830d1` 的已集成 GDN 单份布局和原始 BF16 LM Head，全部诊断由同一个模型进程完成。历史基线、GPU 环境、算子签名、完整逐样本数据和原始日志都随实验归档。

## 原生 Flash Split-K

PyTorch 的 Flash 入口接受 GPU 有效长度和 Split-K 参数。该版本的原生分页入口要求页长为 256 的倍数。本实验沿用 Mini 的 16-token 页，gather 四个物理头，然后用 GPU 有效长度执行 Flash。从同权重长请求的 7 个输出位置和 16 层提取 112 份真实 Q/K/V。记录 #25 和 #175 的首层 CUDA Graph 配对中位时延。

| 方案 | #25 单层中位 | #175 单层中位 | #175 配对降幅 | 与 Compact KV 不同的 BF16 元素 | 对舍入后 FP64 最大相对 L2 |
|---|---:|---:|---:|---:|---:|
| Compact KV | 178.144 µs | 178.149 µs | 0.00% | — | — |
| Flash Split-1 | 120.834 µs | 127.071 µs | 28.68% | 109,395 / 688,128 | 0.17247% |
| Flash Split-2 | 75.781 µs | 75.778 µs | 57.46% | 106,126 / 688,128 | 0.15127% |
| Flash Split-4 | 45.112 µs | 45.511 µs | 74.45% | 103,000 / 688,128 | 0.14591% |
| Flash Split-8 | 32.806 µs | 32.803 µs | 81.59% | 95,824 / 688,128 | 0.14255% |

Split-8 相对 Compact KV 降约 145 µs/层，按 16 层简单外推约 2.32 ms/步。上表时延来自算子对照。Flash 使用相同输入和权重，输出与现有 CUTLASS 存在数值差异。

页长约束见 [对应 PyTorch CUDA 源码](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L579-L589)。

## 长档整机配对

同一进程使用同一个 27B 权重，两个独立 KV/GDN/Graph 池。两臂均使用原 BF16 LM Head，唯一区别是长档 Decode Attention。诊断先跑 256 个输出，单独保存 255 步 logits 误差。正式计时做四组 AB/BA，各 256 个输出，统计第 33 至 240 个 CPU 可见输出的 207 个间隔，排除 Prefill、Capture 和诊断。vLLM 与 SGLang 列来自同权重和同窗口的历史实测，SGLang 长档从第 21 个输出分叉。

| 长档记录 | TPOT | tok/s |
|---|---:|---:|
| Mini Compact KV | 16.3704 ms | 61.09 |
| Mini Flash Split-8 | 13.9727 ms | 71.57 |
| vLLM 历史 | 12.8927 ms | 77.56 |
| SGLang 历史 | 11.2083 ms | 89.22 |

四组 TPOT 降幅 14.267%、14.614%、14.525%、15.486%，配对中位 14.569%，4/4 更快。
255 步 logits 全部有限，0/255 与前版逐位一致，最大绝对误差 14.4375，最大相对 L2 31.71096%。所有 Argmax 相同。

诊断和 8 次正式请求的 256 个输出全部与历史 Mini/vLLM 一致。每次正式请求有 255 Replay、1 Reuse，16 次 Eager 来自 Prefill。验证了 KV/GDN/活跃 Graph 释放及 INT4 Reference 调用为零。最大误差出现在第 25 个输出，Argmax 仍为 token 15。当前结论仅覆盖这个长档续文，需核查误差突增并扩充输入再考虑接入正式后端。

复现可先运行 `probe_flash.py`，再以结果和历史长档 `mini.json` 运行 `flash_model_ab.py`。将已归档的 `20261128_raw_decode_baseline` 和 `benchmark/external_engines` 加入 `PYTHONPATH`。

## 第 25 个输出的误差隔离

四臂强制使用基线的同一段 25-token 续文。仅当前步使用 Flash 的臂在目标之前与基线 logits 逐位相同。仅历史步使用 Flash 的臂在目标位置改回 Compact KV，保留前 23 步更新后的 KV 和 GDN 状态。

| Flash 使用范围 | Max absolute | Relative L2 | Argmax |
|---|---:|---:|---:|
| 仅当前步 | 14.5625 | 33.9150% | 15 |
| 仅历史步 | 14.0156 | 31.5067% | 15 |
| 全部步 | 14.4375 | 31.7097% | 15 |

仅替换当前步也可复现峰值，说明无需跨步误差积累即可放大。仅历史步的对照也有明显偏差，当前数据尚未拆分历史 KV 和 GDN 的贡献。三种路径在目标前后均与基线 Argmax 匹配。下一轮先定位当前步首个放大层，再扩充真实输入验证。
