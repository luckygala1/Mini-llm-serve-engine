# Prefill-12 · GDN output projection on RTX 5090

The earlier 128-token Prefill trace attributed 80.394 ms across 48 GDN output projections by launch order. See the hash-checked trace classification in Prefill-10. Each projection has N=5120 and K=6144. The experiment tests whether the existing ordered BN32 kernel reduces that cost after applying Prefill-11's GDN QKV change.

Both arms use ordered BN32 for MLP gate/up/down and GDN QKV. Only the 48 multi-token GDN output projections change in the candidate. In both arms the same hooks count 48 QKV and 48 output projections per request. The single-token path uses the same underlying Decode implementation. The model was loaded once, with the original 401-linear GPTQ+MSE checkpoint, the archived 16 IDs repeated to 128 tokens, and 20 greedy output tokens. Runtime source f24c92912f98da739562fd6bf1833ddad483da29, RTX 5090, PyTorch 2.13.0+cu132. run.log includes the reused extension SHA256.

|Measurement|Baseline median ms|Ordered median ms|Median paired reduction|Faster pairs|
|---|---:|---:|---:|---:|
|Output projection, CUDA Event|1.657|1.348|18.67%|8/8|
|Time to first token|1032.974|1017.510|1.42%|6/6|
|Complete 20-token request|1426.927|1403.889|1.69%|5/6|
|Steady decode TPOT|14.373|14.372|0.04%|4/6|

The projection comparison used real activations and weights from GDN layers 0, 15, 31 and 47 (indices within the GDN subset), 12 calls per CUDA Event interval, alternating arm order. All four BF16 results matched bitwise and were finite. The two diagnostic requests had bitwise-equal finite logits for all 20 steps. All 14 recorded requests produced the same IDs, released KV/GDN/graph state, and observed one capture, 19 replays, one eager Prefill and zero reference linear calls. The common causal-convolution fallback warning is in run.log.

First-token latency decreased in every measured pair. The complete request decreased in five of six; steady Decode TPOT changed by less than 0.1%. These six pairs share one loaded model, one prompt and one GPU, with weight download and framework installation running on the host. Results express the increment over Prefill-11 on this workload. The external-engine comparison uses a different shared checkpoint.

Run trial.py from a fresh directory with the same paths as Prefill-11, then run analyze.py in the result directory to regenerate comparison.json. The experimental route is confined to the harness.
