# 单请求 27B Decode 的 MLP GEMV 路由验收

Step 16 的真实 Graph 时间线显示，192 个 MLP GEMV 占解码 GPU span 的 52.2%。本轮三档四路实验中，128 线程相对同轮 256 线程的配对中位加速分别为 1.110×（gate/up）和 1.030×（down）。因此本步只改变这两个形状的实现，在相同引擎内验证算子收益能否传递到 TPOT。[三档原始数据](../../int4_gemv_group128_sweep/20261125_135931_crUkve/benchmark_fp32.json)

运行版本为 ead41d0f36c4a074a81071579e2a4b0667d2f3fe。使用 --gemv-backend mlp_w4 可选择这条路径。192 个 g128 MLP Linear 使用四个 warp，其余 209 个继续使用 warp_reduce。两组均使用 BN32 Prefill、graph_paged Attention 和单请求全模型 Decode Graph，窗口为 1。模型在一个 Python 进程中加载一次，每个请求均重新分配状态、捕获 Graph 并在结束时释放。源代码固定于本提交，扩展二进制指纹见 engine.log。

## 测量方法与结果

同一 16-token prompt、同一重建 checkpoint、贪心生成 20 token。诊断轮与正式轮独立。每轮正式计时覆盖 token 3–20 的 18 次完整 engine.step，包括主机调度、token 回读和末步资源回收，区间边界同步。Prefill 和首次 Decode（含 Capture）均在区间外。五轮交替先后顺序。

| 配对轮 | warp_reduce ms/token | MLP w4 ms/token | 配对比 |
|---:|---:|---:|---:|
| 1 | 26.513 | 21.416 | 1.238× |
| 2 | 27.375 | 21.402 | 1.279× |
| 3 | 27.442 | 19.923 | 1.377× |
| 4 | 27.681 | 21.116 | 1.311× |
| 5 | 27.396 | 21.458 | 1.277× |

两组中位 TPOT 分别为 27.396 和 21.402 ms/token，配对中位比 1.279×，配对延迟下降 21.82%。五轮均更快。进程峰值 allocated 显存 15.683 GiB。单请求短上下文数据，模型加载、首 token 延迟和并发吞吐均不在测量范围。

## 正确性与适用范围

两个诊断请求均生成同样的 20 个 token，与 Step 14C 的历史报告逐项一致（prompt 和 checkpoint index 哈希也相同）。每个请求 Capture 1 次、Replay 19 次，唯一 Eager 步为 Prefill。KV、GDN 和 Graph Session 均释放。引擎回归 10 项通过。

Prefill 最后位置 logits 完全一致。19 个 Decode 位置均为有限值且 top-1 一致。最大绝对差 0.2099609375、最大相对 L2 差 0.01631449，均出现在第 18 次 Decode。当前数据不能确认其他 prompt 的生成质量或长上下文误差。保留显式选择与原默认行为；进一步推广前应测多 prompt、固定上下文的逐步 logits、top-1 分歧及质量指标。GDN 的 causal_conv1d 使用环境原有的 PyTorch 路径，两组相同。

## 复现

在 CUDA 扩展已构建的仓库根目录执行。固定 prompt、checkpoint 和可执行文件同本轮结果。

```bash
/workspace/venvs/qwen38-quant/bin/python benchmark/benchmark_mlp_w4_engine.py \
  --model /workspace/models/Qwen3.8-27B \
  --checkpoint /workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21 \
  --prompt /workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt \
  --output /tmp/mlp-w4-engine-new-run.json
```
