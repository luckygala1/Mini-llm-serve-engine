# RTX 5090 · Decode Q/K 统计归约融合

基线为 `14e6506`，已包含 Attention 准备和残差 RMSNorm 两轮融合。复算上轮短档 32 次稳态 Replay，完整 Graph 每步 1001 个节点，其中 16 层 QKV 准备 192 个节点，平均累计 0.21449 ms/步，约占 GPU 首尾跨度的 1.90%。这段时间包含 FP32 GEMV 输出的 BF16 往返、Q/K 平方、均值、epsilon、rsqrt 及布局准备。[基线逐步数据](baseline_trace.json)

Nsight 记录 Q 的 FP32 mean 以 32×16 线程块启动，K 以 64×4 启动。按实际归约结构分别实现两条候选。第一条融合 BF16 舍入和平方，保留两个原生 mean，在输出 kernel 内做 rsqrt、Norm 和 partial RoPE。第二条显式复现向量分量累加、K 的跨 warp 相加，以及两个路径共同的降序 shuffle 依赖树，将准备阶段压缩为单个 kernel。两条候选均按原有位置做 BF16 舍入。[PyTorch CUDA 归约源码](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/Reduce.cuh)

验收从 16 组输入的多幅度、动态范围和换位置 Replay 开始，检查 FP32 inverse RMS 和 BF16 Q/K/V/gate 逐位一致。通过微基准后才进入真实 27B。整机复用上一轮相同的 128/2048 输入、权重和 #33–#240 稳态 Decode 窗口，交替 AB/BA 配对；逐步 logits 校验独立于正式计时。

## 同权重 SGLang 时间线的定位依据

与已归档的 SGLang 0.5.23 短档节点捕获核对了权重及配置 SHA256、完整 128 个输入 ID 和完整 256 个输出 ID，均相同。两份 SQLite 各采集第 33 个输出之后的 32 次 Replay，来自独立时段。基线 Mini 的 QKV 准备平均累计 0.21449 ms/步。SGLang 的 `_fused_qk_rmsnorm_rope_gate_kernel` 平均累计 0.03266 ms/步，每步 16 次。SGLang 的 GPU KV 写入另计 0.01621 ms/步，Mini 的两次 `index_copy_` 也在准备区间之外。该差值是定位本轮的依据。三引擎正式 TPOT 仍使用无 profiler 的结果。[SGLang 节点捕获](../20261129_decode_sglang_nodes/SUMMARY.md) · [三引擎正式基线](../20261129_decode_residual_norm/SUMMARY.md)

## 复算

`analyze_trace.py` 从 SQLite 按已验证的投影、KV 写入与 gather 边界识别准备阶段。`verify.py` 检查各候选的数值记录、重算 GPU 微基准和整机配对，并校验逐步 Replay、输入、输出和时间窗口。

## SM120 离线编译

用与 5090 相同的 Triton 3.7.1，在本地隔离的 Linux 容器中离线编译。首版把 256 元素的列偏移传成归约基址，与 32-lane 的列索引形状不兼容。修正为标量行基址后，平方 kernel 与两种方案的计时和诊断变体共 5 个 kernel 均生成 SM120 cubin。显式归约的计时变体编译结果无共享内存和 PTX barrier。记录包含实测源码 SHA256、编译产物哈希和 PTX 统计。该项只验证编译，数值、Graph Replay 和稳态 TPOT 由 5090 验收。 [离线记录](offline_compile.json) · [Triton 编译入口](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/compiler/compiler.py)

## CPU 归约对照

Triton 3.7.1 解释执行原候选的平方和显式归约。参考用 PyTorch 2.13.0+cpu 逐级复算 Q 的 32-lane 和 K 的 64-lane 向量累加树。随机、高动态范围、混合量级和零行四组数据下，112 个 FP32 均值和 28,672 个平方值全部逐位匹配。故意对换 Q/K 的树会产生 11 处均值差异，覆盖了实际浮点顺序的区别。

解释器的默认 BF16 窄化采用截断。本项对照以 BF16 可精确表示的 FP32 数据隔离平方和归约。另复查五个 SM120 变体生成的 PTX，确认其中 FP32 到 BF16 使用 `cvt.rn`。完整 inverse RMS、RoPE、BF16 输出及整机 TPOT 仍由实机程序检查。GPU 启动命令继续使用已编译的源码 `0b0cf44`。[归约原始记录](offline_reduction.json) · [PTX 指令统计](offline_compile.json) · [Triton 3.7.1 解释器](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/runtime/interpreter.py)

## RTX 5090 算子与真实 27B 配对

实机执行提交 `0b0cf446e0e3757bfc3c9d14fe04426b85f9c6b5`，PyTorch 2.13.0+cu132，Triton 3.7.1，SM120。VS Code 的远端 Git 凭据失效后，直接传入四个固定源码文件，复用远端已有的七个逐字节相同的依赖。远端记录了包及源文件 SHA256，实际后台任务退出 0。

每个方案 24 次换输入 Replay，每次 16 组 QKV。计时及诊断 Graph 的四个 BF16 输出均有限且逐位一致。诊断同时确认 10,752 个 FP32 inverse RMS 全部逐位匹配。算子正式计时使用十组交替 AB/BA CUDA Event，每组重放 32 次。

| 16 层准备阶段 | 控制中位数 | 候选中位数 | 配对中位降幅 | 更快 |
|---|---:|---:|---:|---:|
| 保留原生 mean | 211.23 µs | 75.98 µs | 64.03% | 10/10 |
| 显式 Q/K 归约 | 211.57 µs | 20.67 µs | 90.23% | 10/10 |

显式归约进入 27B 整机。两臂使用同一份 Shared-W4 权重、固定输入、BF16 KV、单请求 Greedy 和 256 输出，各自持有 KV、GDN 和 Graph 池。模型加载、Prefill、预热、Capture 和诊断均在正式窗口之外。每档六组 AB/BA，取第 33 至第 240 个 CPU 可见输出之间的 207 个间隔。

| 输入 | 控制稳态 TPOT | 候选稳态 TPOT | 配对中位降幅 | 更快 |
|---|---:|---:|---:|---:|
| 128 token | 11.46768 ms | **11.18525 ms** | **2.337%** | 6/6 |
| 2048 token | 11.50522 ms | **11.24647 ms** | **2.268%** | 6/6 |

510 步完整 BF16 logits 均有限且逐位一致。24 次正式请求的全部 256 个输出均匹配历史基线，每次执行 255 次 Replay、1 次复用、0 次新 Capture。Eager 计数来自 Prefill，INT4 Reference 为零，KV、GDN 和活跃 Graph 回收检查通过。双臂 PyTorch 峰值分配 19.78 GiB。

## Nsys 短档复算

独立抓取控制与候选各 32 次实际 GPU Replay，两个 SQLite 均核对 SHA256。应用 Q/K 归约后，Graph 的每步节点数从 1001 降至 825。

| GPU 指标 | 控制 | 候选 |
|---|---:|---:|
| QKV 准备节点 / 步 | 192 | 16 |
| QKV 准备累计 GPU 时间 / 步 | 0.21768 ms | 0.02221 ms |
| Graph 内部空隙中位数 | 0.27971 ms | 0.26922 ms |
| Graph GPU 首尾跨度中位数 | 11.28026 ms | 11.66489 ms |

本次 profiler 捕获中候选 Graph 首尾跨度更长。同期未改动的 Gate/Up、Down 与短档 SDPA 累计时间也分别由 3.690、2.021、0.439 ms 增至 3.880、2.107、0.509 ms。按实际观测报告节点归因，未测量这些波动的硬件原因。端到端稳态收益采用前述无 profiler 的交替配对。原始 Nsight 文件在远端 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-exact-norm-20261129-0b0cf44/results/shared_w4/20261129_decode_attention_exact_norm`。[原始配对与日志](gpu_pilot/) · [节点与计时复算](gpu_pilot/verified.json)

## 常规入口 RTX 5090 验收

实测代码 `a6c260156ff19abe8cdd8ab823118baf550c4d3f`。在当前 Shared-W4 CLI 使用 `--ordered-attention-stats --fuse-attention-decode-prepare --stack-attention-qkv` 启用 16 层，入口核对 Q/K 布局、SM120、64 维 partial RoPE及对应的 PyTorch CUDA mean 版本。实机源码 SHA256 与该提交逐一复核。传输后首个启动在解包阶段遇到 GNU tar 拒绝移除非空目录。校验同一份压缩包后保留目录原地解包，随后单次运行 GPU 回归和整机测量。

28 项 Engine、Graph 和 Paged Attention GPU 测试通过，0 跳过。生产入口的真实 Q/K/V/gate 再次通过 24 次换输入 Replay 的逐位检查。六次常规长档 CLI 请求均生成 20 个相同 token，每次 19 Replay。另一个无 profiler 的稳态批次，每档三次均生成与基线一致的 256 个 token，每次 255 Replay、1 次复用、0 次新 Capture。窗口仍为输出第 33 至 240 个之间，INT4 Reference 为零，KV、GDN 和活跃 Graph 生命周期检查通过。

| 输入 | 三次正式 TPOT | 中位 TPOT | token/s |
|---|---|---:|---:|
| 128 token | 11.11696 / 11.12609 / 11.12995 ms | **11.12609 ms** | 89.88 |
| 2048 token | 11.22913 / 11.23061 / 11.45185 ms | **11.23061 ms** | 89.04 |

[生产入口原始数据](integrated/) · [TPOT 与输出复算](integrated/verified.json)

## 同批次三引擎稳态 Decode

同一张 RTX 5090 顺序运行 Mini、vLLM 0.34.0 和 SGLang 0.5.23。权重和配置 SHA256、两档 Prompt、BF16 KV、Greedy、256 输出和关闭前缀缓存的设置一致。每档各三次正式请求，统一第 33 至 240 个 CPU 可见输出区间。SGLang 继续使用经核对的 Marlin N96 补齐适配。

| 输入 | Mini TPOT / token/s | vLLM TPOT / token/s | SGLang TPOT / token/s |
|---|---:|---:|---:|
| 128 token | **11.12609 ms / 89.88** | 12.85334 ms / 77.80 | 11.14198 ms / 89.75 |
| 2048 token | **11.23061 ms / 89.04** | 12.90993 ms / 77.46 | 11.21811 ms / 89.14 |

Mini TPOT 比本批 vLLM 低 13.438% / 13.008%。与本批 SGLang 的中位数相比，短档低 0.143%，长档高 0.111%，三次测量下两档接近。短档三引擎的所有 256 个输出 ID 匹配。长档 Mini 和 vLLM 完全匹配，SGLang 三次分别在第 21、21、47 个 token 与 Mini 分叉，长档比较采用同输入、同权重下的实际运行。

常规入口和三引擎任务均退出 0。核对 Mini 与外部脚本六份 SHA256。逐 token 时间戳和生成 ID 在本机复算后与远端比较 JSON 逐字一致。独立的无 profiler 三引擎数据和前面的同进程增量配对分别报告。[三引擎逐次样本](external/comparison.json) · [外部脚本哈希](external/external-source.sha256)
