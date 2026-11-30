# Shared-W4 Tensor Core Prefill 路由

代码基线为 `941660459b8053ec5839afe021fc3fc56056ea00`。RTX 5090 实测源码为 `494dfd30d3e44af9a032706cbf0c4f98fce18371`。候选作为显式选项保留。

前一版 5090 Profile 中，49/97 rows 的 MLP 投影占 Prefill Kernel 累计时间约 61–62%。当时的一次性 UINT4 解包和 BF16 GEMM 实验降低了 TTFT。当前生产配置已对 Gate/Up、Down、GDN 投影重排，且此前的数值结果显示 BF16 舍入与累加顺序可能改变生成轨迹。因此，本次在最新代码上保留单独的路由、数值对照和正式计时。参见 [Prefill 短档 Profile](../20261128_short_prefill_tensor_core/SUMMARY.md) 和 [多语料 Teacher Forcing](../20261128_prefill_teacher_force/SUMMARY.md)。

## 路由

| 选项 | 可选投影 | 模块数 |
| --- | --- | ---: |
| `off`（默认） | 原 GEMM/GEMV | 0 |
| `mlp` | 64 层的 Gate、Up、Down | 192 |
| `mlp-gdn-upper-half` | MLP 和最后 32 个 Decoder 层中的 24 层 GDN 的 QKV、Z、Out | 264 |
| `mlp-gdn-all` | MLP 和全部 48 层 GDN 的 QKV、Z、Out | 336 |

按实际进入 Linear 的行数分派。候选只处理 49–128 行的已选模块。单行走原 GEMV，其他行数由原有 GEMM 分派。原 `--gemm-backend bn32` 仍可在可用的原始行优先布局下使用。共享权重布局的成对实验在同一模型上切换候选，原路径使用现有 Ordered BN32/BM32/BM64 等分派规则。

解包以 FP32 FMA 应用 BF16 Group Scale 和 Min，按实际物理地址读取 UINT4，输出 BF16 临时矩阵，再执行禁止 BF16 reduced-precision reduction 的线性算子。临时矩阵最大单次 170 MiB，一个完整候选 Chunk 逻辑上写出 37.03 GiB BF16 权重。后者是所有临时矩阵的大小之和，显存峰值和 DRAM 流量仍需实测。每个符合条件的 Chunk 都重新解包，适用范围要由长档 TTFT 验收决定。

## 本轮证据

- CPU Triton Interpreter 审核了五类布局，每类 12,288 个权重值，与独立张量重排结果逐值一致。
- Triton 离线编译成功生成五种 SM120 cubin。源码和二进制 SHA256 在 [offline.json](offline.json)。
- RTX 5090 定向 CUDA 测试 6 passed、0 skipped。验证五种权重布局以及 1/48/49/128/129 行的 GEMV/GEMM 分派。

GPU 验收通过 [run_gpu.sh](../../../experiments/token_rush_p0_prefill/run_gpu.sh) 启动，参数依次为新输出目录、公共 Shared-W4 模型目录、经校验的固定 Prompt 文件和多语料 NPZ。微基准先采集每种投影形状的六组交替 CUDA Event 对照，收益不足时保留数据并退出。通过后采集 WikiText、Code、Math 的 16/49/97/128/177/256/2048 输入长度，交替执行六组完整请求，固定 20 个输出 Token。另跑 128-token Nsight 前后对照，使用事件时间线输出 Kernel 累计耗时、非重叠跨度和间隙。正式端到端耗时使用每个 Token 进入 CPU 时的时间戳，Graph 初次 Capture 和额外数值同步在正式样本之外。


## RTX 5090 实测

驱动 610.57.04，SM120，PyTorch 2.13.0+cu132，Nsight Systems 2025.6.3。公共 Shared-W4 权重 SHA256 为 `c99b7605df7431d56d1917c4e8487e62d2dad4e00d839fac2dc01beb7dcbbe91`。加载 496 个量化 Linear 和 355 个 dense parameter。源码、扩展、语料、配置和实际输入身份见 [实测原始数据](gpu/ab.json) 与 [运行日志及 SHA256](gpu/)。

六种真实投影在 49、97、128 行共 18 档，每档六组 CUDA Event AB/BA，全部 6/6 更快。配对中位延迟降幅 80.75%–90.43%，输出均有限，最大算子相对 L2 为 0.02238%。同模型用 `mlp-gdn-upper-half` 进入整机对照。

| 语料 | 输入 token | TTFT 基线 → 候选 | TTFT 配对降幅 | E2E 基线 → 候选 | E2E 配对降幅 | Decode TPOT 基线 → 候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wikitext2 | 16 | 310.82 → 310.01 ms | 0.15% | 516.43 → 515.62 ms | 0.10% | 10.81 → 10.82 ms |
| code | 49 | 473.43 → 201.21 ms | 57.45% | 678.96 → 406.83 ms | 40.05% | 10.81 → 10.81 ms |
| math | 97 | 731.71 → 260.12 ms | 64.44% | 938.00 → 466.33 ms | 50.28% | 10.85 → 10.84 ms |
| wikitext2 | 128 | 742.31 → 265.92 ms | 64.17% | 950.96 → 474.59 ms | 50.09% | 10.97 → 10.97 ms |
| code | 177 | 1218.54 → 471.53 ms | 61.30% | 1428.25 → 681.32 ms | 52.29% | 11.02 → 11.02 ms |
| math | 256 | 1487.26 → 533.07 ms | 64.17% | 1699.98 → 745.95 ms | 56.13% | 11.17 → 11.17 ms |
| wikitext2 | 2048 | 11948.77 → 4311.95 ms | 63.91% | 12164.30 → 4527.31 ms | 62.78% | 11.31 → 11.31 ms |


每档固定同一输入与 20 个输出，候选启用的 49–2048 档 TTFT 和 E2E 都是 6/6 更快。16-token 对照无候选调用。所有 42 对贪心输出相同，每次 19 个 Decode Replay，INT4 Reference fallback 为 0，KV/GDN 和活动 Graph 按检查释放。TPOT 使用第 2 至 20 个 CPU 可见输出之间的间隔，配对中位变化的绝对值小于 0.08%。控制臂和候选臂的整请求最大 CUDA allocated 均为 19.15 GiB，共用预热分配器的最大 reserved 均为 22.69 GiB。该整请求测法可能掩盖 Prefill 临时峰值。2048-token 输入分 16 块重复解包，共调用候选 4,224 次，逻辑 BF16 临时权重累计 592.5 GiB。

## Teacher Forcing

| 语料 | 一致 Argmax | 控制平均 NLL | 候选平均 NLL | 平均 KL | 最大相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| wikitext2 | 60/60 | 1.763353 | 1.759361 | 0.000389 | 1.51% |
| code | 39/40 | 0.934200 | 0.932631 | 0.000416 | 2.67% |
| math | 40/40 | 1.011276 | 1.006944 | 0.000659 | 48.74% |


140 步 logits 全部有限，Code 有一处 Argmax 变化。独立诊断复现 256-token Math 的第 13 步偏差。最大绝对差为 8.6953，相对 L2 为 48.74%，减去各自均值后的相对 L2 为 90.07%，因此该偏差无法只用常数平移解释。该步两臂的最高概率 token 均为 18，对应概率分别为 99.950% 和 99.971%。此处 KL 为 0.000127，全样本最大 KL 为 0.005263。样本只覆盖七个上下文。保留显式选项，质量敏感的固定配置沿用已有 GEMM 路由。[复算诊断](gpu/math-drift.json)

## 独立 Nsight 对照

相同 128-token WikiText 输入，完成预热后从 Prefill 开始捕获至首个 CPU 可见输出。该输入取语料第 0 行，正式 128-token 计时使用第 1 行。GPU Kernel 计数从 4,620 增至 4,972。累计 Kernel 时间从 728.49 降至 256.26 ms，首尾跨度从 747.11 降至 307.98 ms，区间内空隙从 18.62 增至 51.72 ms。候选记录 264 次 `_unpack`，累计 29.79 ms。原始 `.nsys-rep`、SQLite 与日志保存在远端 `/workspace/token-rush-p0-prefill-494dfd3/gpu_run`，并已校验下载副本 SHA256，独立重算结果一致。[捕获复算](gpu/trace-summary.json) · [原始捕获哈希](gpu/trace.sha256)
