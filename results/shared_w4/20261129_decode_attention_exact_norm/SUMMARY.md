# RTX 5090 · Decode Q/K 统计归约融合

基线为 `14e6506`，已包含 Attention 准备和残差 RMSNorm 两轮融合。复算上轮短档 32 次稳态 Replay，完整 Graph 每步 1001 个节点，其中 16 层 QKV 准备 192 个节点，平均累计 0.21449 ms/步，约占 GPU 首尾跨度的 1.90%。这段时间包含 FP32 GEMV 输出的 BF16 往返、Q/K 平方、均值、epsilon、rsqrt 及布局准备。[基线逐步数据](baseline_trace.json)

Nsight 记录 Q 的 FP32 mean 以 32×16 线程块启动，K 以 64×4 启动。按实际归约结构分别实现两条候选。第一条融合 BF16 舍入和平方，保留两个原生 mean，在输出 kernel 内做 rsqrt、Norm 和 partial RoPE。第二条显式复现向量分量累加、K 的跨 warp 相加，以及两个路径共同的降序 shuffle 依赖树，将准备阶段压缩为单个 kernel。两条候选均按原有位置做 BF16 舍入。[PyTorch CUDA 归约源码](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/Reduce.cuh)

验收从 16 组输入的多幅度、动态范围和换位置 Replay 开始，检查 FP32 inverse RMS 和 BF16 Q/K/V/gate 逐位一致。通过微基准后才进入真实 27B。整机复用上一轮相同的 128/2048 输入、权重和 #33–#240 稳态 Decode 窗口，交替 AB/BA 配对；逐步 logits 校验独立于正式计时。
