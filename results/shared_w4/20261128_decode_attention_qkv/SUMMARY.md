# RTX 5090 · Attention Q/K/V 投影共用 GEMV

基线 `8caf1832641562c1914e732403c781c8261f5029`。Shared-W4 的 16 个 Attention 层中，Q 含 query gate 的 12288 行，K 和 V 各 1024 行，输入均为 5120 维。三路已使用同一 g128 W4 kernel。沿输出行拼接成 14336 行，保留原来的逐行 FP32 累加及 BF16 转换顺序。三条 Prefill 投影仍按原后端调用，读取同一主存储的独立视图。没有改变 Q/gate 排列、RoPE、KV、SDPA 或采样。

同一进程装载一次完整 27B 模型，使用两套独立的 KV/GDN/Graph 池。两臂都启用已验收的 GDN QKV/Z 合并，短档用变长 SDPA、长档用 Compact KV、LM Head 用原 BF16 路径。本轮只切换 Attention 投影。每档四组 AB/BA，各生成 256 token。TPOT 取 CPU 可见输出 #33–#240，排除 Prefill、Graph Capture、预热及诊断。

九组实际权重、两次更换输入，18 组 FP32 和 BF16 位模式均相同。CUDA Event 中位 33.6119 → 30.1416 µs，配对中位降幅 10.272%，12/12 轮更快。微基准只测原始 FP32 投影。

| 输入 | 分开 TPOT | 合并 TPOT | 配对中位降幅 | 合并更快 | Mini / vLLM / SGLang |
|---|---:|---:|---:|---:|---:|
| 128 token | 13.7276 ms | 13.6865 ms | 0.284% | 4/4 | 73.06 / 78.00 / 89.75 tok/s |
| 2048 token | 16.3024 ms | 16.2067 ms | 0.579% | 4/4 | 61.70 / 77.56 / 89.22 tok/s |

- 128 输入逐对降幅 0.078%、0.442%、0.471%、0.126%。
- 2048 输入逐对降幅 0.598%、0.647%、0.561%、0.528%。

78 份诊断 logits 全部有限且逐位一致。16 次正式请求各 256 个输出，均与历史同权重 Mini/vLLM 匹配。每次 255 Replay、1 Reuse、0 Capture，KV/GDN/活跃 Graph 正常回收，INT4 Reference 调用为零。外部数据来自同权重、同 Prompt、同窗口的历史对照。SGLang 长档从第 21 个输出开始分叉。当前增量为独立实测，历史 LM Head 和 Flash 的收益未叠加。

CPU 定向测试 2 项通过，现有 INT4 测试 11 项通过。定向用例使用算子替身验证实际存储视图和单行/多行分流。复现时在独立工作区应用 `candidate.patch`，使用已编译 INT4 扩展，以 `run.py --model MODEL --prompt-artifact PROMPT --baseline ORIGINAL_MINI_JSON --output NEW_JSON` 运行。依赖仓库 `src`、`benchmark/external_engines` 及 `results/shared_w4/20261128_raw_decode_baseline`。

## 常规入口与 GPU 节点

通过 `--stack-attention-qkv` 启用，共 16 组 Attention 投影。常规入口保持 48 组 GDN QKV/Z 合并，六次短档 20-token 请求全部匹配历史前缀，每次 19 Replay，后五次复用 Graph。已提交源码与真机使用文件逐字一致。

长档两臂各捕获 32 次连续 Replay。每步 GPU kernel 节点由 2265 降到 2201，实测减少 32 次 GEMV 和 32 次 BF16 转换。原两类网格 12288 和 1024 各执行 16 和 32 次，合并后 14336 行网格执行 16 次，累计 GPU 时间由 0.5740 ms 降到 0.5133 ms。
Profiler 核函数首尾跨度中位为 16.1557 → 16.0492 ms。两份 Profile 全部输出与正式配对相同。原始 Nsight 数据留在开发机，本文提供节点统计与时间线哈希。
