# Full Decode CUDA Graph v1 (opt-in)

Execution remains in Mini-llm-serve-engine: LLMEngine.step -> HybridModelRunner -> DecodeGraphSession -> model.forward_decode_one -> all 64 layers.

Prefill runs Eager. Single-request, single-token Decode uses a fixed-address input bucket and a request-bound Graph Session. Other batch shapes or buckets beyond graph_max_blocks fall back to Eager.

On first Decode: snapshot the next physical KV slot and all 48 GDN Conv/Recurrent states, warm on a side CUDA stream, wait, restore in place, capture the complete forward, and submit one true Replay. On subsequent Decode: update StaticDecodeInputs and replay. No CPU Scheduler or sampling inside the captured graph.

The session belongs to one request and GDN slot, and is closed before the KV/GDN storage can be recycled. Python GEMV counters do not count Graph replay launches; use runner.decode_graph_stats.replays.

Code: src/mini_llm/engine/cuda_graph_runner.py; src/mini_llm/engine/hybrid_model_runner.py; src/mini_llm/engine/cuda_graph_inputs.py; src/mini_llm/models/qwen3_5/model.py; tests/integration_m1m2/test_decode_graph.py.

Verification on a CUDA 5090 (not yet run):

    PY=/workspace/venvs/qwen38-quant/bin/python
    "$PY" -m pytest -v tests/integration_m1m2/test_decode_graph.py

Then run run_hybrid.py with the same successful GPTQ rebuild checkpoint, fixed 16-token prompt, graph_paged Attention, --decode-graph --graph-max-blocks 4, and --max-new-tokens 20. Compare to Eager using the same checkpoint and prompt, keep capture cost separate from replay. This is a correctness-first implementation, not a fused PagedAttention or established speedup.
