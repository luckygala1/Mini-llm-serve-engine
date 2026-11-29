# RTX 5090 单份 BF16 LM Head 打包复测

以 `d4326bd189f0e0383860eac06e284f4f6714f86c` 为基线。两臂使用同一公共 Shared-W4 27B AWQ 权重、496 个 INT4 Linear、BF16 KV，以及相同的 MLP、Attention 和 GDN 优化。短档使用变长 SDPA，长档使用 Compact KV。GPU 为 RTX 5090 SM120，PyTorch 2.13.0+cu132，驱动 610.57.04，扩展用 NVCC 13.2.51 构建。

BF16 的符号和尾数存入 8 位流，常见指数存入 4 位流，其他指数由按组逃逸表恢复。完整实际 LM Head 权重已在 RTX 5090 逐项核对原始 BF16 位模式。单 Token Decode 直接读取打包权重。Prefill 按需解包，调用原有 BF16 Linear。

## 稳态 Decode

两臂分别启动独立模型进程，以固定顺序运行。每档每臂 3 次 256-token 请求。TPOT 取 CPU 可见输出 #33 到 #240 的 207 步，排除 Prefill、Graph Capture、预热和同步诊断。降幅为两臂中位值之差。

| 输入 | 原 BF16 TPOT | 打包 BF16 TPOT | 中位降幅 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|
| 128 token | 13.1455 ms | 12.6432 ms | 3.82% | 79.09 / 78.00 / 89.75 tok/s |
| 2048 token | 15.8135 ms | 15.2639 ms | 3.48% | 65.51 / 77.56 / 89.22 tok/s |

- 128 档两臂样本为 13.1012 / 13.2623 / 13.1455 ms 和 12.6432 / 12.6068 / 12.8446 ms。
- 2048 档两臂样本为 15.8342 / 15.8042 / 15.8135 ms 和 15.2586 / 15.2639 / 15.2692 ms。
- 相对最初的同权重 Mini，长短档 TPOT 累计下降 21.67% 和 22.45%。vLLM、SGLang 为同权重、同输入与同计时窗口的历史独立记录。SGLang 长档三次分别在第 21、21、47 个 token 分叉。短档 Mini 与 vLLM 的中位差约 1.4%，仍需同一批次复测才能判断领先是否稳定。

## 显存与正确性

首轮验证在逐块检查后残留解包视图，首轮显存字段失效。本次修正脚本在校验结束后释放完整解包张量。LM Head 权重常驻字节从 2,542,796,800 降至 1,984,673,536，减少 21.95%。模型加载后已分配显存从 16.934 GiB 降到 16.414 GiB。五次完整权重解包 CUDA Event 中位 3.3753 ms。

| 输入 | 原 BF16 / 打包 TTFT 中位 | 整请求 PyTorch 峰值已分配显存 |
|---|---:|---:|
| 128 token | 753.09 / 739.95 ms | 17.285 → 19.045 GiB |
| 2048 token | 12189.09 / 11999.14 ms | 17.570 → 19.330 GiB |

峰值增加约 1.76 GiB，包含 Prefill 的临时解包。TTFT 表记录的是同批次请求数据，独立样本不足以单独确认 TTFT 收益。

SM120 编译成功，3 项定向 GPU 测试通过，0 跳过。复测全部 12 次正式请求的 256 个输出与历史同权重 vLLM 一致，每次 255 Replay、1 Reuse、0 新 Capture。KV/GDN 和活跃 Graph 正常释放，INT4 Reference 调用均为零。17 份 Prefill logits 逐位相同。78 份 Decode logits 有限且 Argmax 一致，128/2048 档最大绝对误差 0.03125 / 0.0625，最大相对 L2 0.003567% / 0.003659%。此前实际 CLI 已验证六次 20-token 请求，各 19 Replay，后五次复用。

## 最新 GPU 节点

独立长档请求仅采集第 33 个输出之后连续 32 次 Replay，256 个输出与正式请求一致。每步 1,817 个 GPU kernel 节点。GPU kernel 首尾跨度中位 15.287 ms，忙时间并集 14.822 ms，内部间隙 0.466 ms。原始 Nsight 文件保留在开发机 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-lmhead-single-4`。SQLite 通过 SHA256 比对，再由既有节点解析器计算统计。以下均为每步 GPU kernel 累时，独立于正式 TPOT。

| 算子 | 每步次数 | 累计均值 |
|---|---:|---:|
| MLP Gate/Up GEMV | 64 | 3.755 ms |
| Attention SDPA | 16 | 2.732 ms |
| MLP Down GEMV | 64 | 2.368 ms |
| GDN QKV/Z GEMV | 48 | 1.463 ms |
| 打包 LM Head GEMV | 1 | 1.191 ms |
| Attention KV Gather | 16 | 0.119 ms |

两档保持原有数值正确性门槛。SDPA 仍是主要的长档额外开销，下一项先验收真实 Q/K/V 的 V 输出维拆分。

## 复现

`TORCH_CUDA_ARCH_LIST=12.0 python setup_int4.py --lmhead-only build_ext --inplace`。常规 Shared-W4 入口通过 `--packed-lm-head` 显式开启，建议按整请求峰值评估可容纳的上下文长度。两臂独立运行本目录 `run_single.py`，将仓库 `src` 和 `benchmark/external_engines` 加入 `PYTHONPATH`，设置同一模型、历史 Prompt 与 `--gdn-lane-pack --fuse-gdn-ab-gates`。候选增加 `--packed-lm-head`。权重、本地全量 logits 和二进制文件均留在开发机，归档保存所有复核所需的统计、源码与哈希。
