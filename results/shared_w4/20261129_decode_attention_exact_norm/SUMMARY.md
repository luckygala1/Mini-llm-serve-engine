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
