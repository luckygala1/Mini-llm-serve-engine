# RTX 5090 · 直接分页 Decode 的 BF16 数值定位

基线 `2f5a6e5b1200f274ed7b1238d8dadd7ec618e1fa`，RTX 5090 SM120，驱动 610.57.04，PyTorch 2.13.0+cu132，NVCC 13.2.51。此前完整模型的 2048 档每步 16 层原生 SDPA 累计 2.004 ms，vLLM 同权重采样为 0.285 ms。直接分页的快速候选曾引起续文分叉。本轮用控制输入诊断数值问题并构建等指令粒度的 CUDA 原型。[同权重 GPU 时间线](../20261129_decode_mini_vllm_nodes/SUMMARY.md) · [旧分页候选](../20261128_decode_tiled_paged/SUMMARY.md)

## 差异定位

参考为现有 V 四路 CUTLASS SDPA。在固定 144 页、每页 16 个 token、24 个 Q 头、4 个 KV 头、D=256 的两份随机物理页布局上测 80 组合成输入。每组都用同一 Q/K/V 和有效长度。开启原生 logsumexp 的参考调用逐组核对现有入口输出。

- 随机 Q/K/V 的旧分页候选共 697 个 BF16 输出元素与参考不同，已经在仅一个 128-key tile 时出现。把 QK 换成可精确表示的三值分数，20 组全部逐位一致。Q=0 的均匀分数控制也全部一致。将随机 QK 换成 FP64 累加再转 FP32，差异反增至 987 个元素。目标是匹配参考累加次序。
- 从逐 key 的原生 logsumexp 还原分数。第二次用 BF16 bias 对分数居中，两组不同居中偏移得到相同的 FP32 分数。只替换 QK 的 10 组随机对照中，输出差异 **384 → 7**，完整 softmax logsumexp 全部逐位一致。逐 key 提取用于定位误差。
- 旧 Triton PTX 实际发出 `m16n8k16`。将 Query tile 扩到 32 行、转置两个 MMA 输入，或换 cuBLAS BF16 到 FP32 BMM，八组对照的数值差异计数均相同。固定版本 PyTorch CUTLASS 的 BF16 路径选择 `m16n8k8`。[原生指令形状](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h#L117-L131) · [CUDA PTX MMA 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

## K8 CUDA 原型

用原生指令粒度实现 QK 和 P×V，按物理分页直接读取。QK tile 独立处理 128 个 key，P×V 独立处理 128 个 key 与 64 个 V 列。单独计算 BF16 权重及 tile 分母，最后按原 tile 顺序合并。四路对照只替换指令粒度及与之必要的布局。16 组随机对照覆盖 127、128、129、2047、2048、2049、2177、2304 个有效 key，两份不同物理页映射。

| QK / P×V | FP32 QK 差异 / 528,432 | BF16 输出差异 / 98,304 | 输出最大绝对误差 |
|---|---:|---:|---:|
| K16 / K16 | 221,882 | 623 | 0.001953125 |
| K8 / K16 | 0 | 8 | 0.000244141 |
| K16 / K8 | 221,882 | 622 | 0.001953125 |
| K8 / K8 | **0** | **1** | **1.1921e−7** |

K8 的 FP32 QK 与逐 key 原生分数全部逐位相同。K8/K8 的唯一 BF16 差异发生在 seed 5090、有效长度 2177。当前脚本的计时分支要求合成数值全部逐位通过，因此本次未采集 Graph 性能。另准备了独立计时与最终归一化诊断，提交命令时 VS Code 终端未回显，读回确认远端未创建新运行目录。这个原型仍在实验目录，待 CUDA Graph 微基准、真实 Q/K/V、完整模型续文和 TPOT 验收。

## 复现与数据

把仓库 `src`、本目录、[旧有分页实现](../20261128_decode_sdpa_order)、[V 拆分参考实验](../20261128_decode_attention_value_width) 和 [并行度扫描](../20261129_decode_attention_parallelism) 加到 `PYTHONPATH`。用 CUDA 13.2 构建独立实验库，再运行三个诊断脚本和 K8 对照。

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -shared -Xcompiler -fPIC mma_k8.cu -o /tmp/mma_k8.so
python stage_probe.py --output /tmp/stage_probe_new.json
python score_recovery.py --output /tmp/score_recovery_new.json
python qk_schedule.py --output /tmp/qk_schedule_new.json
python mma_k8_probe.py --library /tmp/mma_k8.so --output /tmp/mma_k8_new.json
```

四轮 JSON、实际日志、来源文件与二进制哈希均保留。原始远端目录在 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1` 下的 `attention-stages.2LIQTb`、`attention-recovery.592nJf`、`attention-qk-schedule.2RvpVk` 及 `attention-mma-k8.XOxZ2W`。
