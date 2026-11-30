# Shared-W4 Tensor Core Prefill 路由

代码基线为 `941660459b8053ec5839afe021fc3fc56056ea00`。本次提交已完成 SM120 离线编译和布局检查，RTX 5090 上的整机验收待执行。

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
- 待完成真实 CUDA 布局和分派测试、代表投影微基准、固定 Teacher Forcing 的 KL/NLL、整机 TTFT/TPOT/E2E、峰值显存和 Nsight 时间线。

GPU 验收通过 [run_gpu.sh](../../../experiments/token_rush_p0_prefill/run_gpu.sh) 启动，参数依次为新输出目录、公共 Shared-W4 模型目录、经校验的固定 Prompt 文件和多语料 NPZ。微基准先采集每种投影形状的六组交替 CUDA Event 对照，收益不足时保留数据并退出。通过后采集 WikiText、Code、Math 的 16/49/97/128/177/256/2048 输入长度，交替执行六组完整请求，固定 20 个输出 Token。另跑 128-token Nsight 前后对照，使用事件时间线输出 Kernel 累计耗时、非重叠跨度和间隙。正式端到端耗时使用每个 Token 进入 CPU 时的时间戳，Graph 初次 Capture 和额外数值同步在正式样本之外。
