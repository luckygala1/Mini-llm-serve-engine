# Prefill-18 · Increase the MLP down GEMM token tile from 16 to 32

Prefill-17 attributed 241.134 ms (25.37% of summed GPU kernel time) to the 64 MLP down projections. Each receives 128 rows with K=17408 and N=5120. Holding BN=32, BK=128, block size=256 threads and per-output FP32 accumulation order fixed, increasing BM from 16 to 32 halves the number of token tiles. Each block now has four output accumulators per thread and reuses the dequantized weight tile across twice as many token rows. This describes the source-level change; hardware memory traffic and occupancy were not measured.

Both arms retained the complete Prefill-16 stack, including ordered GEMM for the other eligible projections and tail-tile LM head sampling. Only MLP down multi-row GEMM changed. Four real activation/weight pairs from layers 0, 15, 32 and 63 were measured in alternating arms. Each GPU event interval covered 12 projections. Every sampled output element matched bitwise and was finite. The operator gate required a positive median paired speedup before timing any complete requests.

| Metric | BM16 median ms | BM32 median ms | Median paired latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| MLP down GPU time | 4.215 | 2.975 | 29.42% | 8/8 |
| First token | 961.788 | 890.885 | 7.51% | 6/6 |
| Complete request | 1372.816 | 1288.025 | 4.99% | 5/6 |
| Steady Decode TPOT | 14.415 | 14.429 | −0.18% | 1/6 |

RTX 5090, original 401-linear 27B GPTQ+MSE g128, one model, one repeated fixed prompt, 20 output tokens. Two diagnostic requests showed finite bitwise-identical sampled logits across all 20 steps. All 14 recorded requests had identical IDs, 401 Prefill GEMMs, one capture, 19 replays, clean release and zero reference linear calls. Formal request samples were six alternating pairs. The host was downloading model and framework dependencies. The measured first-token improvement merits retaining the candidate for this shape and length. Decode showed no improvement. Other prompt lengths, projections and checkpoints remain untested.

To reproduce, copy the Prefill-16 ordered source to candidate.cu and apply candidate.patch using patch candidate.cu. Its verified SHA256 and the locally built extension hash are in run.log. Build prefill18_bm32 with torch.utils.cpp_extension.load for SM120 using -O3 -lineinfo, as recorded in build.log. Use the Prefill-16 checkout src plus the extension directory on PYTHONPATH. Run trial.py in a fresh directory and run analyze.py alongside result.json. Production routing remains at its previously tested setting.
