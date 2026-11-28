# RTX 5090 · 同槽位跨请求 Decode CUDA Graph 复用

前一轮实测第二个 Token 需要约 122 ms，后续每步约 16 ms。当前引擎每个请求都先 warmup 再 Capture，释放请求时关闭 Graph。本实验测量跨请求复用是否能去掉这段固定开销。

在单请求、单 GDN 槽位条件下，用一项闲置 Graph 缓存。请求结束时照常释放 KV 块、清零 GDN 状态，待读回和提交完成后保留 Graph。新请求 Prefill 后检查模型及 KV/GDN 池身份、池地址、槽位、Graph 配置和 owner stream。匹配时绑定新请求 ID，刷新 Block Table，重新载入 token 和位置，清除上一请求的反馈。配置、地址或 stream 变化时关闭闲置 Graph 并重新 Capture。此为独立试验，未接入生产 Runner。运行期间模型和权重固定。

## 配对测量

同一公共 27B INT4 权重、RTX 5090，保留 a/b 窄投影、Attention Q/O，以及 128 输入才使用的实验 MLP / 后段 GDN Tensor Core。对数学 49、WikiText 97、重复 Prompt 128 三个输入各做两对，均生成 20 个 Token。两次 seed 单独执行，排除于正式时间。六对交替次序，两臂用相同模型、相同进程。对照请求每次 Capture，候选正式请求实际 0 Capture、1 Graph 重用、19 Replay。两臂各 1 次 Prefill Eager 路径。对照计时中也常驻候选的一张闲置 Graph，因此下表只比较请求延迟，显存样本不能作为独立部署差值。

| 指标 | 每请求 Capture | 复用 | 配对中位降幅 |
|---|---:|---:|---:|
| 首次 Decode | 122.65 ms | 16.44 ms | 86.61%（6/6） |
| 完整请求，混合三种输入 | 902.66 ms | 781.51 ms | 13.42%（6/6） |
| 完整请求，128 输入 | 676.43 ms | 567.61 ms | 16.09%（2/2） |
| 稳态 Decode TPOT，混合三种输入 | 16.26 ms | 16.17 ms | 0.66%（5/6） |

三种输入的 20 步诊断 logits 全部有限且逐位相同，正式请求的输出 ID 全部相同。保留相同 128 输入、20 输出口径，复用候选为此前 vLLM 322.27 ms 的约 1.76 倍。这里只实测两对 128 输入，首次遇到无缓存请求仍需要 Capture。SGLang 暂无可比数据。

## GPU 边界验证

另用独立模型进程完成 9 个请求。记录了不同物理 Block Table，所有重用均保持同一 GDN 槽位。只生成第一个 Token 时未 Replay，候选缓存仍可用。第二个 Token 命中 EOS 时实际 1 Replay、正常回收资源，下一请求仍可重用。切换 finite 检查、换 owner stream，以及回到原 stream 时均实际重新 Capture，同一新 stream 的后续请求能够重用。所有输出与对应完整诊断基线相符。

本轮未测试并发请求、多槽位或动态替换模型权重。复用图持有静态存储，正式集成需提供明确的缓存生命周期和失效机制。运行 python3 analyze.py 可从原始记录复算。
