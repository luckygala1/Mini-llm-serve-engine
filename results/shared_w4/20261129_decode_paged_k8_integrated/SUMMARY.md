# RTX 5090 · K8 分页 Attention 常规接入与同批次三引擎复测

构建代码 `6c850f0f2ce488561f3bc5d52cafba103dd85a12`，续跑脚本 `d1ef4180ce68fb61ba6193f002e426a44e7bd4e3`。RTX 5090 SM120，驱动 610.57.04，PyTorch 2.13.0+cu132，NVCC 13.2.51。可选 `--paged-attention-k8` 在至少 2048-token 的 Shared-W4 单请求 Decode bucket 使用新扩展。128 档沿用变长 SDPA，Prefill 路由保持原配置。数值修复的同进程独立配对为长档 TPOT 下降 11.89%，764 步固定续文 logits 全部逐位一致。[修复前后配对与数值验收](../20261129_decode_paged_k8_tail/SUMMARY.md)

## 构建和常规入口

用 `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 python setup_int4.py --paged-k8-only build_ext --inplace` 构建并载入新扩展，SHA256 为 `553176e8ff830dc4823be77da2fd40a990a1d7dfe934c812e906024d7a022a85`。复用固定 Down 基线的已构建 INT4 和 LM Head 扩展并核对来源。定向测试 **16 通过，0 跳过**，覆盖跨页、尾块、无效 KV 填充、换输入 Replay 和原路由。首次脚本在测试完成后因为远端缺少 `rg` 退出。用 `grep` 修复，并核对已有扩展和源码的哈希，从真实模型阶段接续。构建和测试只运行一次。

常规 Shared-W4 CLI 加载 496 个 INT4 线性层。六次 20-token 请求与固定 Down 基线的 2048 输入前缀完全一致，每次 Replay 19 次，后五次复用 Graph。稳态 Mini 的六次正式请求各输出 256 个匹配 token，均 255 Replay、1 Reuse、0 Capture，Eager 仅来自 Prefill。请求回收 KV、GDN 和活跃 Graph，INT4 Reference 为零。

## 同批次稳态 Decode

单张 5090 顺序运行三个引擎，共用同一份已校验的公共 27B AWQ 权重、相同配置和原始 Prompt，单请求贪心、BF16 KV、256 输出。关闭前缀缓存。每引擎每档一次独立预热、三次正式请求，计算 CPU 可见输出 #33 到 #240 间 207 个 Decode 间隔。模型加载、Prefill、Capture 和 profiler 在窗口外。

| 输入 | Mini K8 TPOT / tok/s | vLLM 0.34.0 TPOT / tok/s | SGLang 0.5.23 TPOT / tok/s |
|---|---:|---:|---:|
| 128 token | **12.406 ms / 80.61** | 12.852 ms / 77.81 | 11.147 ms / 89.71 |
| 2048 token | **12.519 ms / 79.88** | 12.909 ms / 77.46 | 11.217 ms / 89.15 |

Mini 两档相对 vLLM 的 TPOT 低 3.47% 和 3.02%。全部 256 个生成 ID 一致。SGLang 在短档也全部匹配。长档三次输出分别从第 21、47、142 个 token 与 Mini 分叉，长档速度数据描述同权重、同输入下的实际运行。SGLang 沿用同批次方案中的进程内 Marlin 兼容适配，48 个 GDN N=96 投影的物理宽度补到 128 后切回，原始权重和 scale 校验通过。相较于最初同权重 Mini 的历史 16.3035 / 19.4876 ms，当前 TPOT 分别下降 23.91% / 35.76%。[初始基线](../20261128_raw_decode_baseline/SUMMARY.md)

## 32 次 Graph Replay 的 GPU 节点

独立的 2048 输入捕获从第 33 个输出后开始。GPU 实际执行 K8 的 QK、概率、PV 和归一化四类 kernel，每类每步 16 个节点。32 次 Replay 的节点签名相同。Graph 内的旧 SDPA 与 gather 节点在本次长档均未出现。K8 Attention kernel 平均累计 0.568 ms/步。旧路径同输入的独立采样中，SDPA 2.004 ms、gather 0.117 ms，合计 2.121 ms/步。

| Kernel 组 | 每步次数 | 平均累计 GPU 时间 / 步 |
|---|---:|---:|
| MLP Gate/Up GEMV | 64 | **3.686 ms** |
| MLP Down GEMV | 64 | 2.051 ms |
| GDN QKV/Z GEMV | 48 | 1.439 ms |
| Packed BF16 LM Head | 1 | 1.190 ms |
| 分页 Attention 的 QK / PV / 概率 / 合并 | 16 / 16 / 16 / 16 | 0.377 / 0.146 / 0.013 / 0.032 ms |

每步 1785 个 GPU 节点，GPU kernel 首尾跨度中位 12.425 ms，忙时间并集 11.974 ms，内部间隙 0.451 ms。MLP 两组共 5.737 ms/步，Gate/Up 是当前最大的单组 kernel。分析下一轮时，以当前的相邻行布局和循环调度为基线，先定位权重读、解包和归约成本。[Gate/Up 既有权重读对照](../20261128_decode_gateup_read/SUMMARY.md) · [已测试的循环展开](../20261129_decode_mlp_schedule/SUMMARY.md)

所有原始时间戳由 `compare_decode.py` 复算，与远端 `comparison.json` 逐字一致。新扩展、源文件和时间线哈希已归档。`verify_integration.py` 核对常规 CLI、正式输出、实际 GPU 节点和统计。原始 Nsight 文件保留于 `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-fixed-down-final-1/attention-k8-integrated-20261129-6c850f0/gpu_run`，仓库提交文本、JSON 和分析脚本。
