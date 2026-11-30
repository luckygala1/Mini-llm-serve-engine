# RTX 5090 · GDN recurrent state 原地写回

从真实 27B 的短档 CUDA Graph 重新归因 32 次 Replay。来源是最新有序 Q/K 和直接分页 KV 写入栈的独立节点捕获，记录了真实时间线 SHA256。[GPU 节点归因](current-runtime-trace.json)

| 48 层 GDN 边界 | 实际每步次数 | 累计 GPU 时间 |
| --- | ---: | ---: |
| QKV/Z 合并投影（gridX 8192） | 48 | 1428.86 µs |
| A/B 合并投影（gridX 96） | 48 | 331.83 µs |
| A/B gate 变换 | 48 | 69.64 µs |
| Conv Pack、更新与 Q/K 头扩展 | 48 | 84.29 µs |
| FLA Recurrent Delta Rule | 48 | 183.28 µs |
| Recurrent State D2D copy | 48 | 70.68 µs |
| Gated RMSNorm | 48 | 49.91 µs |
| GDN Out 投影 | 48 | 605.62 µs |

每个拷贝恰有 3 MiB，位于同一 CUDA Stream 上的 FLA Kernel 和 Gated RMSNorm 之间。每步累计拷贝 144 MiB 状态。之前的有序 Q/K 基线也有同样 48 个拷贝，累计 78.77 µs 每步。A/B 路径在捕获时通过辅助 Stream 与主流交换依赖，需用事件时间线解释重叠。32 个实际 Graph root launch 共伴随 31 次 CPU Event 等待，等待覆盖整步结果读回。GDN 投影、Conv、状态更新与写回都已在 Graph 内。[独立历史复算](baseline.json)

已安装 Transformers 5.22.2 将单步 recurrent 分派给 FLA 0.6.0。安装版本的源文件哈希已记录。现有 Kernel 的每个 CTA 读写同一 head 内的一段不重叠 V 列。该 CTA 先完整加载自己的状态块，计算后写回对应地址。因此候选继续调用现有 FLA Kernel，将输入状态与输出状态参数指向同一个预分配 FP32 Tensor。Prefill、FP32 Recurrent 运算顺序和 Q/K L2 归一化走原合同。兼容检查锁定已审查安装版和单 token Shared-W4 布局。[安装版哈希](installed-backend.txt) · [FLA 上游接口](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gated_delta_rule/fused_recurrent.py)

## 单层 GPU 验收

实测 `d07b8c9f2219a73880aaa158fa2bd874e3dbc405`。两臂从相同 FP32 状态独立开始，32 次换输入 Replay 的 BF16 输出和 FP32 状态全部有限且逐位一致。缓冲区地址固定且状态每步更新。六组交替 CUDA Event 计时，单层中位从 6.215 降至 3.873 µs，配对降幅 37.61%，6/6 更快。[微基准原始数据](micro/probe.json)

## 完整模型

实测源码 `547a7df45984089e62e51cb6268d06f3e8cd6d45`，28 项 CUDA Engine、Graph、Attention 回归通过，0 跳过。固定 128/2048 token 输入，256 个 Greedy 输出，第 33–240 个 CPU 可见输出作为稳态窗口，每档六组 AB/BA。

| 输入 | 控制 TPOT | 候选 TPOT | 配对降幅 | 更快 |
| --- | ---: | ---: | ---: | ---: |
| 128 token | 11.31215 ms | 11.13182 ms | 1.686% | 6/6 |
| 2048 token | 11.28483 ms | 11.13148 ms | 1.355% | 6/6 |

510 步全部 BF16 logits 有限且逐位一致，24 个计时请求全部生成原历史 Token IDs。每次实际 255 次 Replay、1 次复用，KV、GDN、活动 Graph 回收正确，INT4 Reference 为 0。双臂 PyTorch GPU allocated 峰值为 19.78 GiB。短档 E2E 配对中位降低 1.17%，长档降低 0.08%。[整机原始数据](gpu/model.json)


## 独立 Nsight

同短档、每臂 32 次 GPU Replay。Graph 内每步 3 MiB D2D copy 的个数从 48 降为 0，控制臂的累计拷贝耗时为 73.42 µs。48 个 FLA 节点的累计 GPU 时间为 189.74 → 185.47 µs。A/B gate、Conv Pack、Gated RMSNorm 和 GDN Out 节点数均为每步 48。正式整步收益采用无 profiler 对照。原 `.nsys-rep`、SQLite 位于 `/workspace/token-rush-p1-gdn-state-547a7df/gpu_run`，已下载校验。[控制臂节点](gpu/trace-control.json) · [候选节点](gpu/trace-candidate.json)

候选进入最终的显式可选 Decode 配置，保持同一 FLA 算术。当前证据覆盖 SM120、单请求、固定 BF16/FP32 Typed Layout 和已核查依赖。
