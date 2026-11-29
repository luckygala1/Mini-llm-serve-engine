# Same-weight single-request comparison

The workload uses revision `f2e0cac39907e7b1ed7fdb210363dd33cc18f993` of `abihsoro/Qwen3.8-27B-AWQ-INT4`. Each runner verifies the complete model file and config, checks the archived 16 input IDs, repeats them eight times, and requests 20 greedy output IDs. One model occupies the GPU at a time. All three engines receive token IDs directly. The workload measures a resident model serving one short request.

## Primary runs

- **Mini Engine.** The public checkpoint maps to 496 packed linears and a dense BF16 LM head. The loader selects BN32 for Prefill. Decode uses shape-based GEMV routing, stacked MLP gate/up, the fused epilogue, decode norm and GDN convolution, and a per-request CUDA Graph. To measure the optional ordered BN32 implementation separately, build with `python setup_int4.py --ordered-bn32-only build_ext --inplace` in the CUDA environment. Run the Mini runner with `--gemm-backend ordered_prefill` and a fresh output path. Its report records the backend and checks that exactly 336 validated MLP/GDN projections use it. On SM120, `--gemm-backend ordered_prefill_tiled` additionally uses the 32-row tile for MLP projections with 49 through 128 flattened input rows. Single-token Decode retains its GEMV path. The report records eligible MLP module count separately from ordered module count. Keep each backend report separately identified. Use `compare_requests.py DIRECTORY --mini-report PATH` to compare the alternate Mini run with the same original external reports.
- **vLLM and SGLang.** Each uses the same local model directory, BF16 activations, one running sequence, a 160-token context limit, and greedy sampling with EOS ignored. Prefix reuse and tokenizer initialization are disabled. The frameworks select their own supported kernels.
- **Sampling.** Each process makes six sequential requests. The first is a diagnostic or warmup. The remaining five are repeated observations within that process. Keep the individual samples, median and range. Startup or model-load costs and concurrent serving require different workloads.

With the actual framework environments, run `run_shared_mini.py` once and `run_external.py --engine vllm` and `run_external.py --engine sglang` sequentially. All three accept `--model`, `--prompt-artifact` and a new `--output` path. Name the primary outputs `mini.json`, `vllm.json`, and `sglang.json` in one directory. Run `python compare_requests.py DIRECTORY` to check the workload and summarize the results.

The primary metric is elapsed host time from request submission until all 20 generated token IDs are available. Mini records each CPU-visible step and the trailing device synchronization separately. The external runners time the synchronous token-ID API through return of the list. Each reported ratio divides an external engine's median by Mini's median. The summary also reports 20 output IDs divided by the complete request duration in seconds. This single-request effective output rate includes Prefill. Mini’s latency reduction relative to each external framework uses that framework’s median request latency as the denominator. Negative values indicate Mini took longer. These runs are sequential and unpaired. The summary reports every index at which another engine's greedy IDs differ from Mini's. A timing result alone cannot establish model quality.

## First-token and decode diagnostics

Mini records per-token CPU availability relative to submission. Its mean TPOT including the first decode step is the time between token 1 and token 20 divided by 19. Its steady TPOT uses token 2 through token 20 and excludes the first decode step, which includes graph setup.

For the two external engines, run a separate process with `--engine-timing` and its own output path. vLLM reports frontend first-token latency and engine-core first/last token timestamps. SGLang reports first-token latency and decode throughput at the tokenizer manager. The diagnostic checks the scheduler's Prefill completion timestamp before accepting SGLang's first-token boundary for a nonstreaming request. These clocks and endpoints differ. Use these metrics to investigate Prefill and Decode within each engine. Use the primary request timings for the common cross-engine latency ratio.

The historical 401-linear GPTQ+MSE stack has a different weight representation and LM head. Its paired internal optimization results belong to their original baseline and workload.

After both instrumented runs finish, pass their directory using `--diagnostic-dir DIRECTORY` to `compare_requests.py`. Use the filenames `vllm.json` and `sglang.json` within that directory. The report validates each diagnostic against its own primary run, including framework version, weight and config hashes, prompt, and all six greedy sequences. It outputs five individual samples per metric with median and range. Cross-engine ratios come exclusively from the primary runs.

On SM120, `--gemm-backend ordered_prefill_down64` extends the tiled route to use BM64 for MLP down at 97–128 input rows with N=5120, K=17408 and g128. Gate/up retain the preceding tiled route. Rebuild the ordered extension before selecting this mode. The shared-weight runner records the number of BM64-eligible down modules in `down64_linears`. Use a separate result file for this backend. The original 401-linear checkpoint's timing results do not establish the public checkpoint's latency.

The optional `ordered_prefill_qkv_tiled` mode inherits the down64 route and dispatches the SM120 GDN QKV projection (N=10240, K=5120, g128) to BM32 at 49–64 and 81–128 rows. The report records eligible QKV modules in `qkv_tiled_linears`. Shared-weight timings require a separate run.

Select `ordered_prefill_gdn_out` to retain the QKV route and also tile the SM120 GDN output projection (N=5120, K=6144, g128) at 49–128 rows. The public runner records the number of eligible output modules in `out_tiled_linears`. Its timing must be measured on the shared checkpoint.

On SM120, `ordered_prefill_gate_up64` extends the GDN output route by using BM64 for the 128 MLP gate/up projections (N=17408, K=5120, g128) at 97–128 rows. The shared-weight report records their count in `gate_up64_linears`.

On SM120, `ordered_prefill_attention_qo` extends `ordered_prefill_gate_up64` to the measured g128 Attention Q and O shapes (12288×5120 and 5120×6144). It uses BM32 for 49–96 rows and BM64 for 97–128 rows. The eligible module count is reported as `attention_qo_linears`.

On SM120 with the rebuilt ordered extension, `ordered_prefill_gdn_ab` extends `ordered_prefill_attention_qo` to g128 GDN a/b (48×5120) for 2–128 rows. Reports list the eligible module count in `gdn_ab_linears`.

Use `--reuse-decode-graph` to measure warm, cross-request Decode Graph on a single GDN slot. The benchmark runs its usual finite-check diagnostic, then records one separate unmeasured non-diagnostic capture under `graph_seed`. All five measured requests must replay the retained graph and report one reuse with zero captures. Record cold capture separately when comparing engines.

Library callers can enable this mode with `build_hybrid_engine(..., decode_graph=True, graph_reuse=True, max_num_seqs=1)` or `runner.enable_decode_graph(reuse=True, ...)`. The runner retains at most one idle graph after request resources are returned. Use `runner.clear_decode_graph_cache()` after draining requests before changing weights, buffers, or model execution flags, and to release idle graph memory. Graph reconfiguration clears the idle capture automatically.

For shared symmetric AWQ g128 on SM120, build the group128 extension with
`python setup_int4.py --group128-only build_ext --inplace`. Pass
`--symmetric-vec4` to select the reduced-parameter-read MLP Decode path.
The loader verifies the exact BF16 minimum relation for each eligible
projection before capture. Keep the model weights read-only after loading,
as with the existing stacked gate/up path. Prefill continues to use the
stored scales and minima. Reports record the 192 eligible projections and
64 stacked gate/up groups when enabled.

`--stack-gdn-ab` enables one Warp Reduce launch for the two bias-free
GDN a/b projections on the validated 48×5120 g128 shape. Prepare the
stacked weights after loading and before the first Decode Graph capture.
Both original submodules remain read-only views of the same backing weights.

`--fused-kv-gather` enables fused packing of the paged K/V and Boolean
mask before the existing masked SDPA on the verified SM120 shape.
Use it with the Shared-W4 checkpoint's 24 query heads, 4 KV heads,
head dimension 256 and block size 16. The option requires Triton.

`--rowpair-gate-up` requires `--symmetric-vec4` and the rebuilt
group128 extension. It assigns two independent output rows to a
single CTA for each of the 64 stacked gate/up projections. A separate
experiment found a regression when applying two rows per CTA to the
down projection.

`--paired-down` uses a separate layout for the 64 Shared-W4 MLP down
projections (N=5120, K=17408). It requires `--symmetric-vec4`,
`--gemm-backend ordered_prefill_gdn_ab` and both rebuilt extensions
(`--group128-only` and `--ordered-bn32-only`). Decode reads two warp
rounds of packed weights with one 32-bit load per lane. The matching
Prefill GEMM indexes the same packed buffer in logical K order. The
layout is an opt-in runtime conversion from the original checkpoint.
On SM120, the 5120×17408 Decode kernel runs 17 fixed pairs of group rounds
using the same packed allocation and FP32 accumulation order. See
[the original layout measurements](../../results/shared_w4/20261128_decode_paired_down/SUMMARY.md)
and [the fixed-loop A/B](../../results/shared_w4/20261129_decode_mlp_schedule/SUMMARY.md).

`--paired-gate-up` interleaves adjacent rows within each of the 128
Shared-W4 gate and up projections before stacking them. It requires
`--rowpair-gate-up`, `--gemm-backend ordered_prefill_gdn_ab`, and rebuilt
group128 and ordered BN32 extensions. Prefill and Decode address the same
packed weights. See [the RTX 5090 results](../../results/shared_w4/20261128_decode_gateup_read/SUMMARY.md).

`--compact-kv` requires `--fused-kv-gather`. For single-token Decode
with a Graph context bucket of at least 2048 tokens, gather one K/V
copy per KV head and pass its six associated query heads as six
independent rows to masked SDPA. Use `--corpus /workspace/reference/token-rush/data/quality/chunks.npz`
with `run_shared_mini.py` to exercise the fixed 2048-token WikiText slice.
The steady runner was verified with a 144-block bucket on RTX 5090. See [the measured results](../../results/shared_w4/20261128_decode_compact_kv/SUMMARY.md).

`--varlen-kv` enables native variable-length masked SDPA for buckets
up to 384 tokens and requires `--fused-kv-gather`. The GPU computes the
valid length and retains an aligned masked tail where needed by the
reference normalization. For longer graphs, `--compact-kv` still selects
the compact layout. This path uses the ATen efficient-attention op
verified on RTX 5090 with PyTorch 2.13.0+cu132. See [the measured results](../../results/shared_w4/20261128_decode_sdpa_order/SUMMARY.md).

`--gdn-lane-pack` packs the 48 GDN QKV, 48 GDN Z and 48 GDN output
projections when loading the pinned Shared-W4 checkpoint. It requires
SM120, `--gemm-backend ordered_prefill_gdn_ab`, and rebuilt group128 and
ordered BN32 extensions. QKV and Z interleave adjacent rows and the two
bytes used by each lane. GDN output interleaves the lane bytes within
each row. Ordered Prefill GEMM and Decode GEMV read the same allocation.
The loader verifies the exact symmetric BF16 scale/minimum relation
before dropping the original layout. The option is opt-in and the
original checkpoint is unchanged.
See [the RTX 5090 integration results](../../results/shared_w4/20261128_decode_gdn_shared_layout/SUMMARY.md).

`--stack-gdn-qkv-z` requires `--gdn-lane-pack` and combines QKV
and Z into one lane-pair GEMV and one BF16 cast at each of the 48 GDN
layers during single-token Decode. Prefill still reads the individual
views of the packed allocations. See [the RTX 5090 paired results and
kernel counts](../../results/shared_w4/20261128_decode_gdn_qkv_z/SUMMARY.md).

`--stack-attention-qkv` combines Q (including its sigmoid gate), K and V
in one g128 W4 GEMV during single-token Decode of the Shared-W4 model.
The three Prefill projections retain their existing GEMM routes and read
views of the same packed allocation. See [the RTX 5090 paired and node-level
results](../../results/shared_w4/20261128_decode_attention_qkv/SUMMARY.md).

`--fuse-gdn-ab-gates` requires `--stack-gdn-ab`. It precomputes the
read-only GDN decay coefficient and combines the decode casts, sigmoid,
softplus and scaling in one Triton launch per GDN layer. The original BF16
rounding and multi-row Prefill route remain in place. See [the RTX 5090
verification](../../results/shared_w4/20261128_decode_gdn_ab_gates/SUMMARY.md).

`--packed-lm-head` enables the single-copy BF16 LM Head on SM120 for the
pinned Shared-W4 checkpoint. Build it using
`TORCH_CUDA_ARCH_LIST=12.0 python setup_int4.py --lmhead-only build_ext --inplace`.
Decode reads the packed weights and Prefill temporarily expands them before the
original BF16 projection. See the [RTX 5090 retest and memory tradeoff](../../results/shared_w4/20261128_decode_lmhead_single/SUMMARY.md).

`--split-attention-v` requires `--compact-kv` and uses four V column
slices in the Shared-W4 SM120 Decode buckets of at least 2048 tokens.
The slices share the gathered Q/K, take independent V views and call
native CUTLASS SDPA. The result keeps the original query-head and
feature order. Short buckets and Prefill keep their existing routes.
See the [matched RTX 5090 experiments](../../results/shared_w4/20261128_decode_attention_value_width/SUMMARY.md).

`--paged-attention-k8` enables direct-paged BF16 Attention on SM120 for
Shared-W4 single-token Decode buckets of at least 2048 tokens. It requires
`--compact-kv`. Build its extension with
`TORCH_CUDA_ARCH_LIST=12.0 python setup_int4.py --paged-k8-only build_ext --inplace`.
The option preserves shorter buckets and Prefill on their existing routes.
The CLI emits `paged_k8_decode` for the selected graph bucket.
[27B numerical and performance validation](../../results/shared_w4/20261129_decode_paged_k8_tail/SUMMARY.md).


### GDN Decode Graph stream

The Shared-W4 Mini runner accepts `--gdn-ab-stream` with
`--fuse-gdn-ab-gates` and `--stack-gdn-ab`. Each Decode Graph Session
owns its auxiliary stream and passes it to the model during warmup and
capture. GDN submits the fused B/A path on that stream and joins before
the recurrent update. [RTX 5090 pairing and node-level evidence](../../results/shared_w4/20261129_decode_gdn_ab_stream/SUMMARY.md)

`--fuse-gdn-conv-pack` requires `--stack-gdn-qkv-z` on the validated
Shared-W4 SM120 shape. For an initialized single-token GDN state it combines
the projection's BF16 cast, width-four convolution, and Q/K head expansion in
one launch. The original Conv output and state rounding are preserved.
[RTX 5090 paired Decode evidence](../../results/shared_w4/20261129_decode_gdn_conv_pack/SUMMARY.md)

`--fuse-attention-decode-prepare` requires `--stack-attention-qkv` on the
Shared-W4 SM120 shape. It retains the native FP32 Q/K normalization statistics
and fuses the remaining normalization, BF16-rounded partial RoPE and output
layout for single-token Decode.
[RTX 5090 paired Decode evidence](../../results/shared_w4/20261129_decode_attention_prepare/SUMMARY.md)

`--fuse-decode-residual-norm` enables the single-token graph epilogue on the
prepared Shared-W4 SM120 decoder. The kernel retains the BF16 projection and
residual rounding points, then produces both the next residual and the
normalized input. [RTX 5090 paired evidence](../../results/shared_w4/20261129_decode_residual_norm/SUMMARY.md)
