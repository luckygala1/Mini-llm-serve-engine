# RTX 5090 · Attention QKV 准备融合

以 `06516a0` 为基线。同一 RTX 5090 SM120、同一公共 27B Shared-W4 AWQ checkpoint，496 个 INT4 Linear、BF16 KV、原有 GDN 双流及卷积融合。基线短档已有 32 步采样。逐层沿同一 stream 识别 INT4 QKV 投影、两次 KV 写入和 gather，QKV 准备共 528 个节点，平均 0.55528 ms/步。现有 SDPA/K8、KV 写入和采样保持原逻辑。[基线对照](../20261129_decode_gdn_conv_pack/SUMMARY.md)

## 数值筛选和算子数据

实测驱动 `d1a81027a82daf53b6a0567187bbd0a2472c28f7`。对 16 组独立投影输入和 Norm 权重做 12 次动态 CUDA Graph Replay。直接在 Triton 里归约的方案共 3 个 Q 和 1 个 K BF16 元素与参考路径不同，最大绝对差为 0.0078125 / 0.00390625。其 V 和 gate 均逐位相同。保留 PyTorch FP32 均值和 rsqrt 的候选，所有 Q、K、V、gate 元素均 finite、逐位一致，输出地址稳定。

后者在同一准备阶段 kernel 中完成 Norm 的其余运算、按原 BF16 舍入顺序做 partial RoPE，并直接写连续的 Q/K/V/gate。十组 CUDA Event AB/BA 配对的 16 层准备阶段中位数从 590.824 µs 降至 211.172 µs，配对中位降幅 **64.26%**，10/10 更快。实验保留了两个数值方案的数据。正式整机只使用通过逐位门槛的原统计归约方案。

## 真实 27B 稳态 Decode

两臂共用同一份权重，独立 KV、GDN 和 Graph 池。单请求 Greedy，输出 256 个 token，每档六组交替 AB/BA，从第 33 到第 240 个 CPU 可见输出的 207 步计算 TPOT。Prefill、模型加载、预热、Capture 和诊断不计入该窗口。

| 输入 | 控制中位 TPOT | 候选中位 TPOT | 配对中位降幅 | 候选更快 |
|---|---:|---:|---:|---:|
| 128 token | 12.14783 ms | **11.62311 ms** | **4.284%** | 6/6 |
| 2048 token | 12.18410 ms | **11.67051 ms** | **4.209%** | 6/6 |

两档各 255 步完整 BF16 logits finite 且逐位一致。全部 24 次正式请求的 256 个 token 匹配同权重基线，均 255 Replay、1 Reuse、0 新 Capture，Eager 来自 Prefill。INT4 Reference 调用为 0，KV、GDN 与活跃 Graph 回收检查通过。双臂独立缓存和 Graph 共用模型，PyTorch 峰值分配 19.78 GiB。

## GPU 节点归因

独立运行捕获短档各 32 次稳态 Replay，原始 SQLite 经 SHA256 核对并在本机复算。准备区间由 QKV INT4 节点和两次 KV 写入界定，覆盖 16 层。门控区间由 SDPA 结束及 O projection GEMV 界定，候选连续 gate 布局省掉原 reshape 拷贝。两臂生成序列一致。

| GPU 时间线 / Decode | 控制 | 候选 |
|---|---:|---:|
| QKV 准备节点 | 528 | 192 |
| QKV 准备累计时间 | 0.55910 ms | 0.21355 ms |
| Attention 门控节点 | 48 | 32 |
| Attention 门控累计时间 | 0.05700 ms | 0.03136 ms |
| 全 Graph 节点 | 1609 | 1257 |
| 全 Graph kernel 首尾跨度中位数 | 11.95987 ms | 11.46027 ms |
| Graph 内部空隙中位数 | 0.39824 ms | 0.33044 ms |

全图少 352 个节点，QKV 准备与门控累计少 0.37119 ms。诊断时间线与无 profiler 的 TPOT 单独统计。两份 Nsight 报告及 SQLite 位于 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-prepare-20261129-d1a8102`。仓库保留源文件哈希、逐步验证、配对数据及 [复算脚本](analyze_trace.py)。

## 常规入口验收

实测 `64b6465305d41be7767ac7e3e4c9e34a868336c3`。使用 `--fuse-attention-decode-prepare --stack-attention-qkv` 显式启用 16 层。正式 kernel 仅提供保持原统计归约的版本，其输出复跑 12 次换输入后仍逐位一致。形状和设备提前检查。Prefill 走原元数据路由。

Graph、Engine 和 Paged Attention 共 **28 项通过，0 跳过**。常规长档 CLI 的六次 20-token 请求全部匹配历史输出，每次 19 Replay，后五次复用 Graph。独立的六次 256-token 请求均匹配原基线，每次 255 Replay、1 Reuse、0 新 Capture。

| 输入 | 常规入口 TPOT 三次样本（ms/token） | 中位 TPOT | token/s |
|---|---|---:|---:|
| 128 token | 11.54905 / 11.55063 / 11.55205 | **11.55063 ms** | 86.58 |
| 2048 token | 11.67806 / 11.66426 / 11.67556 | **11.67556 ms** | 85.65 |

常规入口验证与独立配对数据分别归档。关键源码和已有 CUDA 扩展均核对 SHA256。[定向测试及原始 JSON](integrated/)

## 本轮同批次三引擎

在同一张 5090 上顺序运行 Mini、vLLM 0.34.0 和 SGLang 0.5.23。使用同权重及同配置哈希、固定输入、Greedy、256 输出、BF16 KV，关闭前缀缓存。每档每引擎 3 次正式请求，统一计算输出 #33 至 #240 的 CPU 可见间隔。SGLang 沿用经过验证的进程内 Marlin N96 补齐适配。

| 输入 | Mini | vLLM | SGLang |
|---|---:|---:|---:|
| 128 token | **11.551 ms / 86.58 token/s** | 12.855 ms / 77.79 token/s | 11.143 ms / 89.75 token/s |
| 2048 token | **11.676 ms / 85.65 token/s** | 12.912 ms / 77.45 token/s | 11.219 ms / 89.14 token/s |

Mini 的 TPOT 比 vLLM 低 **10.14% / 9.58%**，比 SGLang 高 **3.66% / 4.07%**。短档所有输出逐 token 相同，两档 Mini 与 vLLM 也都完全匹配。长档 SGLang 三次相对 Mini 分别从第 239、21、21 个输出分叉，长档时间对应同权重和输入下的不同续文。相对最初同权重 Mini，当前常规入口短档及长档 TPOT 累计下降 29.15% 和 40.09%。

远端退出 0，最新常规 Mini 与外部引擎原始时间戳和 token 由已锁定的比较脚本独立复算，与远端输出逐字一致。外部脚本复用 [上轮三引擎驱动](../20261129_decode_gdn_conv_pack/run_external.sh)，实际执行文件均核对 SHA256。原始运行目录 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-prepare-external-20261129-64b6465`。[实验原始数据](external/comparison.json)
