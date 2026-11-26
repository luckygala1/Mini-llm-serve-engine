# GEMV-01 · RTX 5090 稳态 Decode 节点采集

实测 ca6cf6465f2dec2dc77c34ec4ca4d5155fce3865，RTX 5090，驱动 610.57.04，PyTorch 2.13.0+cu132。固定 position 32、有效 KV 长度 33，每次恢复同一份状态。完整模型 Capture 与预热在采集区间外。32 次 Replay 的 Graph Launch 与 GPU kernel 通过 correlationId 关联，每次 2842 个相同节点。驱动沿用仓库固定上下文采集流程，切换为 decoder_mlp_head_vec4 并开启 48 层 GDN Decode Conv 融合和两项 Norm 融合。末次 token 为 46265，资源释放断言通过。

平均每次 Replay 首个至末个 GPU Kernel 时间跨度 14.3967 ms。401 次 GEMV 累计 10.8611 ms，相当于该跨度的 75.44%。各行累计值为 32 次 Replay 的均值。时间线包含 profiler 开销，端到端 TPOT 需要独立测量。

|后端|输出宽度 N|每步调用数|累计 ms/步|占 GPU 跨度|
|---|---:|---:|---:|---:|
|Vec4|17408|128|4.8227|33.50%|
|Vec4|5120|64|2.3979|16.66%|
|W4|10240|48|1.0819|7.52%|
|W4|5120|64|0.8630|5.99%|
|W4|6144|48|0.6746|4.69%|
|Vec4|248320|1|0.4941|3.43%|
|W4|12288|16|0.4031|2.80%|
|W4|1024|32|0.1236|0.86%|

首选目标为 MLP gate/up 单投影 Vec4，N=17408、K=5120，每个 Decode 有 128 次相同形状投影。两条投影读取同一激活，权重独立。拟检验一个假设：成对处理 gate/up 并共享输入装载或分组输入和，能否降低两次投影合计的 GPU 时间。权重流量仍保留，额外寄存器压力可能抵消收益。若该组累计耗时降低 10%，按本时间线预计节省约 0.482 ms GPU 时间；尚无完整引擎加速测量。

对同形状 group128_vec4 运行 NCU 2026.1，收到 ERR_NVGPUCTRPERM。用例输出 finite，NCU 没有返回 DRAM 吞吐、occupancy 或 warp stall。优先级有 GPU 时间线依据，共享输入工作是否构成主要硬件开销仍待确认。平台开放计数器后，优先测原 kernel 的 DRAM 读取吞吐、缓存命中率、寄存器数与主要 stall，然后再决定是否实现候选。

复核时用 analyze.py 读取 profile.sqlite。远端原始 trace 与数据库位于 /tmp/gemv01-status/，本次只归档文本、脚本和逐步 JSON。
