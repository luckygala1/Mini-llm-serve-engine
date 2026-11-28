# RTX 5090 · 固定续文分叉诊断与对称 INT4 GEMV

基线代码 `36b64a2a92d8339eb90fadb51f2b4b21b04cd243`，同一份公共 AWQ W4 权重。完整 SHA、GPU、Torch 与模型加载统计见 JSON。两项实验独立执行。Attention 只做诊断，GEMV 计时使用原 Attention。

## 分页 Attention 的第 21 个输出

对上一轮两条实际 Prompt，各固定前 64 个原 Mini 生成 Token。三条 Graph 分别运行原 SDPA、分块分页 Attention、原 SDPA 加同层影子候选。每次保留实际 argmax，然后覆盖下一步输入，并让 Graph 重新从同一个 CPU Token 初始化反馈。各臂 1 Capture、63 Replay，资源回收与零 Reference 通过。16 层影子 Attention 使用与原路径完全相同的 Q/K/V 及 KV pool，且影子执行的 63 步最终 logits 和原路径逐位一致，证明诊断未改变原输出。

| Prompt | 逐步 argmax 一致 | 同层 Attention 相对 L2 中位 / 最大 | 最终 logits 最大相对 L2 | 平均 KL |
|---|---:|---:|---:|---:|
| 128 Token | 63/63 | 0.129% / 0.337% | 42.98% | 0.00004095 |
| 2048 Token | 62/63 | 0.116% / 0.206% | 34.84% | 0.00049270 |

2048 Token 的第 21 个输出在固定上下文下复现。原路径的 15 和 22 都是 19.375，argmax 取 15。候选的 22 为 19.500，15 为 19.375，argmax 取 22。此步完整 logits 最大绝对差为 0.125，KL 为 0.001980。原始 JSON 的 `old_at_candidate` 和 `candidate_at_old` 按对方 `topk(2)` 的第一项索引，在原路径存在并列时应以 `argmax` 和 `ids/values` 看实际选择。固定续文使后续 43 步重新一致，先前自由生成中持续分叉和反馈上下文变化相容。

同层输入已固定时也出现差异，因此首次分叉无需依赖错误的 KV 页映射或反馈 Token 就能复现。当前结果确认存在 Attention 数值漂移，且端到端 logits 会放大部分误差。两条 Prompt 的覆盖有限，暂不将候选升为默认。未用 FP64 Attention oracle 判定哪一侧算术更接近数学参考。

## 对称 INT4 GEMV 微基准

该公共 g128 checkpoint 的 minimum 由加载器构造为 `−8 × scale`，且可在 BF16 精确表示。候选在 kernel 中以相同 scale 计算 minimum，移除 minimum 全局读取，保留原 FP32 累加和归约。仅针对该权重的 MLP 两种矩阵。常规 GPTQ+MSE 的不对称 minimum 没有使用此候选。

每种形状轮换 9 套真实层权重，Capture 后更换输入验证 Replay。与同一扩展的原 Vec4 和已安装稳定 Vec4 比较，FP32 输出均有限且逐位相同。两臂分别使用 12 个交替顺序的 CUDA Event 配对。SM120 的两臂 ptxas 均为 40 寄存器、1 barrier、零 spill。

| MLP 矩阵 | 基线中位 | 候选中位 | 配对延迟降幅 |
|---|---:|---:|---:|
| 合并 gate/up，34816 × 5120 | 73.77 µs | 69.80 µs | 5.12%（12/12） |
| down，5120 × 17408 | 36.07 µs | 35.14 µs | 2.58%（12/12） |

这两组投影在上轮 2048 Token 节点时间线上合计 7.54 ms。微基准改善需要独立通过整机 TPOT 验证。PTXAS 输出不用于声称实际 DRAM 吞吐。

## 27B 整机配对

沿用同权重、两个 Prompt、原 Paged SDPA、相同 Graph 和 CPU-visible Token 边界。单进程加载一个模型，两套独立 KV/GDN/Graph 会话。每档每臂先用 40 个输出验证，39 份 Decode logits 均有限且逐位一致。每档四组交替 AB/BA，单请求完整生成 256 个 Token，计算第 33 至 240 个输出之间的 TPOT。每次正式请求均为 0 Capture、1 Reuse、255 Replay。八组 256-ID 续文全部与已归档原 Mini 相同，零 INT4 Reference 且资源释放通过。

| 输入 | 原 Vec4 TPOT | 对称 Vec4 TPOT | 配对降幅 |
|---|---:|---:|---:|
| 128 Token | 16.3239 ms | 16.0079 ms | 2.00%（4/4） |
| 2048 Token | 19.4935 ms | 19.2014 ms | 1.56%（4/4） |

候选中位速度为 62.47 / 52.08 tok/s。上一轮同权重 vLLM 分别为 78.00 / 77.56 tok/s，SGLang 为 89.75 / 89.22 tok/s。SGLang 长档存在不同续文。跨引擎数据为独立运行，各轮计时口径相同。当前收益仅来自 GEMV 参数读取，没有和实验分页 Attention 叠加。

## 可复现性

`forced.py` 与上一轮的 `paged_split.py` 配合运行。提供同权重目录、固定 Prompt artifact，以及上一轮的 `mini.json` 与 `candidate.json`。输出中的日志和统计可通过 `python summarize.py` 重算。

独立算子 A/B 的 C++ 变更见 `symmetric.patch`。从记录的基线取 `csrc/optimized/int4_gemv_group128.cu`，对副本应用补丁后以 `symmetric.cu` 和 `probe.py` 放在同一目录。设置 `TORCH_CUDA_ARCH_LIST=12.0`，指定独立的 `TORCH_EXTENSIONS_DIR`，用 qwen38-quant 的 Python 执行。脚本验证权重 SHA，记录扩展 SHA。整机 `model_ab.py` 复用算子扩展和上一轮的 `raw_decode.py`，通过 MD 中列出的文件锁定 Prompt 与时间边界。日志中的 Python 调用计数仅覆盖首次 Graph Capture，真实 Replay 计数另外核对。

## 正式入口

已通过 Shared-W4 CLI 的显式 `--symmetric-vec4` 接入。通用 loader 不启用此选项，GPU 资格和精确 minimum 关系在 INT4 构造时验证。Graph Capture 与 Prefill 都走原有控制流，唯一新增 CUDA 实现为带对称参数的 Vec4 符号。RTX 5090 用 `setup_int4.py --group128-only build_ext --inplace` 构建后，定向 CUDA 回归 33 项通过、0 项跳过，其中包含拒绝不对称 minimum 的检查。正式 CLI 识别 192 个对称 MLP 投影、64 个 gate/up 合并组。五次预热后请求各 0 Capture、1 Reuse、19 Replay，20 个 Token 与本轮整机对照原序列的前 20 个一致。短 CLI 只用于正式入口验收；整机稳态性能来自上表的长输出配对。
