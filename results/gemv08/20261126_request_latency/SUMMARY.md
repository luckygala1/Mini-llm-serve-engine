# GEMV-08 · 较长输入的请求延迟，以及首次 Decode 预热成本

同一 RTX 5090 与 GPTQ+MSE g128 27B 权重。比较合并后的原 Vec4 与 GEMV-07 的单份共享布局，两臂都使用融合后的 epilogue、两项 Norm 与 GDN Conv。将归档的 16 个固定 ID 重复至 64 或 128 个，仅用来控制输入形状。每次单请求生成 20 token。配置为 block size 16、64 个物理块、Graph 桶宽 10、Prefill token 预算 128；两个长度的 Prefill 均一次完成。图实例按请求创建并释放。测量对象为模型已加载后的引擎请求。

每个长度先进行两次逐步 logits 对照，然后交替进行 6 对 AB/BA。表中时间为各臂中位数，百分比为每对单独计算后取中位数。总用时从 add_request 之前至第 20 个 token 并完成设备同步，包括 Prefill 和首次 Capture。TTFT 与首个 Decode 步的时间边界为返回已读回 CPU token 的 engine.step。TPOT 仅覆盖第 3–20 个输出。布局转换、加载权重和逐步数值诊断均在正式计时外。

## 原 Vec4 与共享布局，均使用 3 次预热

|输入|稳态 TPOT ms，原 → 共享|配对 TPOT 降幅|首次 Decode 步 ms，原 → 共享|完整请求 ms，原 → 共享|完整请求配对变化|
|---:|---:|---:|---:|---:|---:|
|64|14.837 → 14.678|1.12%，5/6 更快|250.692 → 342.846|1186.393 → 1278.608|增加 6.24%，1/6 更快|
|128|14.866 → 14.678|1.28%，5/6 更快|228.626 → 271.566|1707.247 → 1741.191|增加 1.24%，2/6 更快|

首个 Decode 步包含 Session 建立、预热、Capture 及首个 Replay。此组用时不能把差异进一步归因于某一个 CUDA 操作。

## 固定共享布局，对照每个新请求的预热次数

|输入|首次 Decode 步 ms，3 → 1|完整请求 ms，3 → 1|完整请求配对降幅|更快轮数|
|---:|---:|---:|---:|---:|
|64|247.264 → 136.594|1161.291 → 1040.668|9.20%|6/6|
|128|257.022 → 131.485|1731.444 → 1601.860|7.95%|6/6|

在两个长度上，诊断请求分别观测到 3 与 1 次 _warmup_static。稳态 TPOT 配对变化分别为增加 0.15%、降低 0.10%。本次可复现收益集中在按请求支付的首次 Decode 成本。第一组与第二组独立执行，不能将其百分比合并成另一组对照。这里的一次预热已在加载进程内、固定形状的重复请求上验证，尚未覆盖所有形状、依赖版本及服务冷启动路径。

共 56 个请求，每个长度的 28 个请求输出完全相同的 20 个 ID；两组各自的诊断 logits 均有限，20 步最大绝对差为 0。每请求 1 Capture、19 Replay、1 Prefill Eager；资源释放和零 Reference Linear 检查通过。保留原默认行为，预热策略是现有引擎配置。当前没有这组工作负载的 vLLM、SGLang 对照。

## 128-token Prefill 的下一处热点

独立进程在原 Vec4 布局运行一条完整请求预热，再用 cudaProfilerStart/Stop 单独采集下一条请求的 Prefill，末尾先同步设备。Nsight Systems 2025.6.3 的实际 GPU 记录为 **401 次 BN32，累计 1187.02 ms，占全部 GPU Kernel 累计耗时的 99.0%**。分母是捕获区间内 Kernel 时长之和。grid=(544,8) 对应 17408 输出宽度的 128 次 MLP gate/up 投影，累计 481.62 ms；grid=(160,8) 的不同 5120 输出宽度矩阵合计 406.45 ms，单凭网格不能继续拆分。这使 MLP gate/up 的长输入 GEMM 成为比继续微调 Decode 更直接的 TTFT 优化目标。优先检验复用 BF16 Tensor Core GEMM 能否在计入 INT4 解包、BF16 舍入和临时缓冲后仍降低 17408 × 5120 投影延迟。当前尚无该候选性能或精度数据。

## 复现与证据

采用 GEMV-06 编译的配对 GEMV 和 GEMV-07 的 build_probe.py、paired_bn.cu，使用后者的环境及 PYTHONPATH。将 long.py 和 warmup/warmup.py 分别在新的空目录执行。analyze.py 接受结果目录和 shared 或 one_warmup。profile_prefill.py 与 long.py 放在同目录，单独使用 nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop 采集，导出 cuda_gpu_kern_sum。GPU 时间线及 SQLite 在开发机 /tmp/gemv08job-fVgj/，本目录归档统计与 SHA256。所有正式计时独立于 profiler。
