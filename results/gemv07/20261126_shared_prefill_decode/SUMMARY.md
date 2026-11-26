# GEMV-07 · Prefill 与 Decode 共用一份 gate/up 权重

GEMV-06 的成对 32 位 Decode 读取要求离线重排。保留原 BN32 读取布局时，64 层需要额外 5.3125 GiB 的量化码。本实验让 BN32 直接用逻辑 K 坐标计算重排后的字节偏移，保持反量化、BF16 舍入与乘加顺序。Decode 沿用 GEMV-06。Prefill 的 gate/up 行视图与 Decode 的合并投影共享底层存储，逐层检查了存储地址。

RTX 5090、SM120、PyTorch 2.13.0+cu132、CUDA 13.2。在 f24c92912f98da739562fd6bf1833ddad483da29 的独立工作树使用 GEMV-06 候选，另行编译 paired BN32。两组独立进程，每组单次加载同一 27B INT4 模型，固定 16-token prompt、20-token greedy 生成。每组先做两个诊断请求，再跑 8 对 AB/BA。每对通过两个 TPOT 的比值计算降幅，表中延迟为各臂中位数。

|对照基线 → 共享布局|16-token Prefill 完整 step，ms|Prefill 配对变化|稳态 TPOT，ms/token|TPOT 配对变化|请求峰值分配，GiB|
|---|---:|---:|---:|---:|---:|
|双份布局、成对读取 → 共享|334.036 → 335.917|增加 0.13%|14.390 → 14.227|降低 0.23%，7/8 更快|21.096 → 15.722|
|原 Vec4、单份布局 → 共享|335.212 → 336.388|增加 0.29%|14.542 → 14.413|降低 0.95%，6/8 更快|15.716 → 15.716|

第一组所有配对的请求峰值和请求前活跃分配量都减少 5,770,313,728 字节，即 5.374 GiB。5.3125 GiB 是额外量化码的逻辑大小。表中为 PyTorch 分配器的 max_memory_allocated，每个请求前重置。模型加载、布局转换、分配器保留显存与驱动开销均在此峰值口径之外。第二组每次只保留一种权重布局，按层转换，转换期分配峰值另记为 layout_peak_bytes。

直接对照原 Vec4 的单对 TPOT 降幅范围为 −3.82% 至 +5.41%。Prefill 配对中位增加约 0.96 ms。Prefill 计时覆盖引擎第一步直到 CUDA 同步；Decode 测第 3–20 个 token 的 engine.step，两端同步。重排与首次 Capture 排除在以上两个稳态 Decode 指标之外。对照支持继续在该短上下文工作负载检验共享布局；长 prompt、其他 batch 和并发请求尚未测量。

两组共 36 个请求生成同一组 20 个 token，两个对照各自 20 步诊断 logits 均有限、最大绝对差为 0。每请求 1 次 Capture、19 次 Replay、1 次 Prefill Eager，KV/GDN/Graph Session 均释放，Reference Linear 调用为 0。另用 3 组 (N,K) 和 5 个 T（2、15、16、17、33）对照原 BN32，15 项 GPU 输出均有限且逐位相同。未切换默认后端。外部框架未参与本次测量。

## 复现

在上述基线应用 GEMV-06 归档的 candidate.patch 并构建 group128 扩展，沿用该工作树的其余已验证扩展。将 csrc/adasprint/int4_bn_tile.cu 复制为与 build_probe.py 同目录的 paired_bn.cu，执行 patch paired_bn.cu < prefill.patch。设置 TORCH_CUDA_ARCH_LIST=12.0、MAX_JOBS=2，将工作树的 src、benchmark、项目根目录以及 build_probe.py 所在目录加入 PYTHONPATH。使用 qwen38-quant 环境依次运行 test_layout.py、engine.py 与 direct/direct.py，两个整机进程各在独立空目录启动以保留 result.json。analyze.py 接受结果目录和基线类型 dual 或 vec4。直接对照数据位于 direct/。
