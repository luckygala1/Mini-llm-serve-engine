# Same-weight single-request comparison

The workload uses revision `f2e0cac39907e7b1ed7fdb210363dd33cc18f993` of `abihsoro/Qwen3.8-27B-AWQ-INT4`. Each runner verifies the complete model file and config, checks the archived 16 input IDs, repeats them eight times, and requests 20 greedy output IDs. One model occupies the GPU at a time. All three engines receive token IDs directly. The workload measures a resident model serving one short request.

## Primary runs

- **Mini Engine.** The public checkpoint maps to 496 packed linears and a dense BF16 LM head. The loader selects BN32 for Prefill. Decode uses shape-based GEMV routing, stacked MLP gate/up, the fused epilogue, decode norm and GDN convolution, and a per-request CUDA Graph. The ordered BN32 variant from Prefill-10 applies to a separate historical experiment. Any comparison using that additional implementation needs its own run and label.
- **vLLM and SGLang.** Each uses the same local model directory, BF16 activations, one running sequence, a 160-token context limit, and greedy sampling with EOS ignored. Prefix reuse and tokenizer initialization are disabled. The frameworks select their own supported kernels.
- **Sampling.** Each process makes six sequential requests. The first is a diagnostic or warmup. The remaining five are repeated observations within that process. Keep the individual samples, median and range. Startup or model-load costs and concurrent serving require different workloads.

With the actual framework environments, run `run_shared_mini.py` once and `run_external.py --engine vllm` and `run_external.py --engine sglang` sequentially. All three accept `--model`, `--prompt-artifact` and a new `--output` path. Name the primary outputs `mini.json`, `vllm.json`, and `sglang.json` in one directory. Run `python compare_requests.py DIRECTORY` to check the workload and summarize the results.

The primary metric is elapsed host time from request submission until all 20 generated token IDs are available. Mini records each CPU-visible step and the trailing device synchronization separately. The external runners time the synchronous token-ID API through return of the list. Each reported ratio divides an external engine's median by Mini's median. The summary also reports 20 output IDs divided by the complete request duration in seconds. This single-request effective output rate includes Prefill. Mini’s latency reduction relative to each external framework uses that framework’s median request latency as the denominator. Negative values indicate Mini took longer. These runs are sequential and unpaired. The summary reports every index at which another engine's greedy IDs differ from Mini's. A timing result alone cannot establish model quality.

## First-token and decode diagnostics

Mini records per-token CPU availability relative to submission. Its mean TPOT including the first decode step is the time between token 1 and token 20 divided by 19. Its steady TPOT uses token 2 through token 20 and excludes the first decode step, which includes graph setup.

For the two external engines, run a separate process with `--engine-timing` and its own output path. vLLM reports frontend first-token latency and engine-core first/last token timestamps. SGLang reports first-token latency and decode throughput at the tokenizer manager. The diagnostic checks the scheduler's Prefill completion timestamp before accepting SGLang's first-token boundary for a nonstreaming request. These clocks and endpoints differ. Use these metrics to investigate Prefill and Decode within each engine. Use the primary request timings for the common cross-engine latency ratio.

The historical 401-linear GPTQ+MSE stack has a different weight representation and LM head. Its paired internal optimization results belong to their original baseline and workload.
