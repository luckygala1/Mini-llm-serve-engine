# RTX 5090 · Shared-W4 steady raw Decode

Mini baseline uses `724d2b018789857a2cd9740cae0259ea156161d6`, PyTorch 2.13.0+cu132, 496 packed INT4 modules, fused Decode Conv/RMSNorm and stacked MLP gate/up. Mini and the external engines use the same public AWQ checkpoint; the model, configuration and exact prompt IDs are recorded in the JSON outputs. The short prompt repeats the prior fixed IDs, and the longer prompt is one contiguous WikiText-2 slice.

Each engine uses one request, greedy, 256 output IDs, BF16 activations and KV, and zero speculative tokens. Profiling, finite checks and process startup are separate. All measurements use the CPU visibility of output IDs. The timed interval starts when output #33 is visible and ends when output #240 is visible, covering 207 raw Decode steps. This excludes Prefill, Capture, first Decode and request-end release. Each arm uses three measured requests per input. Mini additionally checks its diagnostic and warmup prefixes, Graph capture/reuse/replay counts, no INT4 Reference and release of KV/GDN/session state. Mini uses 24 and 144 Graph blocks for the two prompts, giving each exactly enough capacity to finish. The long prompt's 16 Prefill chunks account for 16 Eager Prefill events. No Decode fallback was measured.

| Input | Mini TPOT / tok/s | vLLM 0.34.0 TPOT / tok/s | SGLang 0.5.23 TPOT / tok/s |
|---|---:|---:|---:|
| 128 | 16.303 ms / 61.34 | 12.821 ms / 78.00 | 11.142 ms / 89.75 |
| 2048 | 19.488 ms / 51.31 | 12.893 ms / 77.56 | 11.208 ms / 89.22, divergent continuation |

All 256 output IDs match between Mini and vLLM for both prompts and repeat runs. vLLM's measured engine-step API uses delta Token IDs, disabled prefix caching, disabled detokenization, and its native Marlin route. Mini has a correctly drained Graph before all measured requests, each of which has 0 Capture, 1 Reuse and 255 Replay. The two engines have different host API implementations around the common Token-ID delivery boundary.

## SGLang compatibility and output parity

A process-local adapter keeps the original 96-column projection bytes and scales for all 48 affected GDN layers. It pads only the physical Marlin output to 128 with zero-valued symmetric INT4 and slices the runtime result back to width 96. The checkpoint files and installed package are unchanged. SGLang delivers Token IDs via the streaming Engine API at stream interval 1. Its three measured short-context repetitions match all 256 Mini and vLLM IDs. At 2048, all requests emitted the complete 256 IDs, but the first divergence from the stable Mini/vLLM sequence was at outputs 21, 21 and 47. SGLang's long row measures same-weight, same-input raw Decode with a different continuation and cannot certify sequence parity. No deterministic configuration was tested.

The first GPU attempt validated all 48 padded loads and obtained three complete short runs. Its long request did not deliver all 256 outputs at context capacity 2304. Giving SGLang 32 more positions enabled full length. The following run stopped on a strict repeated-greedy-ID assertion. The final run preserves actual outputs and independently recomputes each divergence. Separate logs preserve these results. The shared-weight baseline runner's first Mini attempt also hit a harness check that expected one Prefill chunk; the completed baseline counts 16 at 2048 input, with Prefill still outside the scored interval.

## Nsight evidence

An independent 2048-input request captured only Decode after output #33 using Nsight Systems node tracing. All 32 CUDA Graph launches have the same node signature (2,681 GPU kernels per replay). The median GPU span is 19.353 ms and busy-time union is 18.737 ms. The median internal gap is 0.615 ms. Raw Nsight artifacts are on the GPU host at `/workspace/shared-benchmark-prep-20261127/gpu-acceptance-20261128/raw-decode-shared-v2`, with SHA256 in `trace_sha256.txt`.

| Kernel group | Count per step | Mean GPU time per step |
|---|---:|---:|
| All INT4 GEMV | 432 | 11.339 ms |
| Stacked MLP gate/up and MLP down Vec4, included above | 128 | 7.542 ms |
| 16 layers of SDPA | 16 | 2.657 ms |
| Dense BF16 LM-head GEMV | 1 | 1.625 ms |

The repeated copies, gather and masks around SDPA are visible separately in `nodes.json`. Their sum is not treated as an engine-step latency. The 2048-input Mini TPOT is 3.18 ms above the 128-input result, while the 16 SDPA calls alone account for 2.66 ms in the long trace. This led to a split-GQA candidate that reads each physical page directly and merges partial softmax statistics in a second kernel after the existing KV write.

## Paged Attention candidate

The isolated two-arm Graph test uses the production attention dimensions, changes physical page IDs and valid lengths under Capture, poisons unused pages with NaNs, checks fixed output addresses and exact KV writes, and compares finite outputs. The six lengths passed. The largest relative L2 difference was 0.2454%. Timing uses ten alternating-order CUDA Event pairs, 100 replays per arm per interval.

| Graph bucket | Baseline → Split Paged | Paired reduction |
|---|---:|---:|
| 24 blocks, valid 367 | 63.53 → 12.32 µs | 80.61% (10/10) |
| 144 blocks, valid 2201 | 258.28 → 24.62 µs | 90.47% (10/10) |

This test isolates one attention layer with synthetic BF16 Q/K/V. See the full model rows below for end-to-end behavior.

## Full 27B candidate

The candidate changes only Decode Attention. Both whole-model arms use the same weight, prompts, KV type, Scheduler, and graph replay path. They were measured sequentially in separate processes, with three independent measured samples per arm and context. The following reductions compare the two TPOT medians.

| Input | Original Mini | Split Paged Mini | TPOT reduction | First differing output |
|---|---:|---:|---:|---:|
| 128 | 16.3035 ms / 61.34 tok/s | 15.0532 ms / 66.43 tok/s | 7.67% | None through 256 |
| 2048 | 19.4876 ms / 51.31 tok/s | 15.5730 ms / 64.21 tok/s | 20.09% | #21, original 15 / candidate 22 |

Each candidate run produced 256 outputs and performed 255 actual Graph replays. All candidate repeats gave the same sequence within each input. Both passed finite checks in the independent first 40 outputs. The long-context difference limits this measurement to an experiment and changes the continuation after #21. Same-context, forced-continuation verification is still required before treating the long path as numerically equivalent. Mini's production backend is untouched. The result narrows the measured raw gap with vLLM to 1.17× and 1.21× TPOT for the two inputs.
