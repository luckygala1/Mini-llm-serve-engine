# GEMV-03 · 集成 Gate/Up 和更新热点

正常入口 run_hybrid.py 新增 --stacked-gate-up。使用 --gemv-backend decoder_mlp_head_vec4 与 --fused-gate-up 复现 GEMV-02 的组合。加载后按输出行一次性合并权重和量化参数。多 token 仍由原子模块读取对应视图。仅在模型已加载并完成设备放置后启用，随后权重只读。

在 RTX 5090 上运行 27B INT4、16-token 固定 prompt、20-token 贪心生成、graph_paged、BN32、两项 Norm 融合和 GDN Conv 融合。与 GEMV-02 对照逐项比较全部 20 个生成 ID，一致。CLI 的有限值检查通过，401 个 INT4 Linear，1 capture、19 replay、1 prefill eager，Reference Linear 0，KV/GDN 均已释放。CUDA 峰值分配 15.72 GiB。CLI calls 统计 Python 分流，Graph 实际执行次数由以下节点时间线核实。

固定位置 32、有效 KV 长度 33，32 次 Replay 的节点签名完全相同。每次 2586 个 kernel 节点，337 个 INT4 GEMV，其中合并 gate/up 为 64 个 N=34816 的 Vec4。GEMV-01 对应 2842、401 和 128 个 N=17408 的 Vec4。新路径每次减少 256 个总节点以及 64 个 GEMV 调用。当前合并 gate/up 的平均累计时间为 5.105 ms，占 15.359 ms GPU 节点跨度的 33.24%；MLP down 为 2.604 ms。两次独立 trace 的时钟和采集扰动未经配对控制，不用节点跨度相除推导加速。完整引擎性能证据见 GEMV-02 的 16 对直接对照。

下一轮仍优先检查合并 gate/up。仅减少 launch 后该组仍是最大热点。后续候选应与一次 N=34816 Vec4 调用配对，保持输出精度，并在当前融合栈上直接测整机。原始计数器权限限制仍使访存根因待确认。
