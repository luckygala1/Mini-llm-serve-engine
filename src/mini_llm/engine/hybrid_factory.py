"""Separate opt-in factory: no behavior change to the existing build_engine()."""
from __future__ import annotations
import torch
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.sampler import Sampler
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.models.qwen3_5.loader import load_int4_weights
from mini_llm.models.qwen3_5.ops import hf_gdn_ops
from mini_llm.ops.int4_linear import GEMV_BACKENDS, extension
from .block_manager import BlockManager
from .kv_cache_manager import KVCacheConfig, KVCacheManager
from .gdn_state_manager import GDNStateManager
from .hybrid_model_runner import HybridModelRunner
from .scheduler import Scheduler, SchedulerOutput
from .llm_engine import LLMEngine


class HybridEngine(LLMEngine):
    def step_decode_window(self, sampling_params, *, max_steps=4):
        """Return token lists, collecting once after a finite Greedy Decode window.

        Prefill and ineligible schedules use the existing explicit single-step
        path. This opt-in API does not change LLMEngine.step()'s scalar outputs.
        """
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        runner = self.model_runner
        # A pending window owns its KV/GDN state until collection and commit.
        if runner._poisoned or runner._pending is not None or runner._token_readback_pending:
            raise RuntimeError("Complete or abort the pending Runner operation before scheduling")
        scheduled = self.scheduler.schedule()
        seq_map = {seq.seq_id: seq for seq in self.scheduler.running}
        if (len(seq_map) != 1 or self.scheduler.waiting
                or not runner.can_use_decode_graph(scheduled, seq_map, sampling_params)):
            decode_steps = sum(count for seq_id, count in scheduled.num_scheduled_tokens.items()
                               if seq_map[seq_id].num_computed_tokens >= seq_map[seq_id].num_prompt_tokens)
            output = self._execute_scheduled_step(scheduled, sampling_params)
            return {"sampled_token_lists": {sid: [token] for sid, token in output["sampled_tokens"].items()},
                    "executed_decode_steps": decode_steps, "discarded_decode_tokens": 0,
                    "execution": "single_step"}

        try:
            window = runner.prepare_graph_window(scheduled, seq_map, sampling_params, max_steps=max_steps)
            _, tokens = runner.execute_graph_window(window, sampling_params)
            runner.enqueue_graph_token_readback(tokens)
            token_ids = runner.wait_graph_token_readback()
            if len(token_ids) != window.num_steps:
                raise RuntimeError("Graph window readback lost generated tokens")
            # Device state now describes ALL submitted steps, even after an EOS.
            runner.complete_graph_window(window)
            seq = seq_map[window.first_batch.seq_id]
            emitted = []
            for token_id in token_ids:
                seq.append_token(int(token_id))
                emitted.append(int(token_id))
                if seq.is_finished:
                    break
            # CPU Sequence describes the accepted prefix. A post-EOS GPU state is
            # retired below, never rewound and resumed as though it were that prefix.
            self.scheduler.mark_computed(SchedulerOutput({seq.seq_id: len(emitted)}))
            discarded = window.num_steps - len(emitted)
            runner.decode_graph_stats["discarded_tokens"] += discarded
            if seq.is_finished:
                runner.free_sequence(seq)
        except Exception:
            runner._poisoned = True
            raise
        return {"sampled_token_lists": {seq.seq_id: emitted},
                "executed_decode_steps": window.num_steps,
                "discarded_decode_tokens": discarded, "execution": "graph_window"}

    def add_request(self, seq):
        if seq.num_computed_tokens or seq.num_cached_tokens or seq.block_table or seq.output_token_ids:
            raise ValueError("Hybrid admission requires a fresh request")
        if seq.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        # No eviction/preemption in v1; reject impossible single-request reservations.
        manager = self.model_runner.kv_cache.block_manager
        max_processed = len(seq.prompt_token_ids) + seq.max_new_tokens - 1
        if max_processed > manager.num_blocks * manager.block_size:
            raise ValueError("Request exceeds total KV capacity; increase num_blocks")
        if max_processed > self.model_runner.model.config.max_position_embeddings:
            raise ValueError("Request exceeds model context capacity")
        active = list(self.scheduler.waiting) + [s for s in self.scheduler.running if not s.is_finished]
        if any(s.seq_id == seq.seq_id for s in active):
            raise ValueError("Duplicate active request ID")
        return super().add_request(seq)


def assemble_hybrid_engine(model, config, *, device="cuda", dtype=torch.bfloat16,
                           block_size=16, num_blocks=64, max_num_seqs=1,
                           max_num_batched_tokens=16):
    if min(block_size, num_blocks, max_num_seqs, max_num_batched_tokens) <= 0:
        raise ValueError("Engine capacities must be positive")
    blocks = BlockManager(num_blocks, block_size, enable_prefix_cache=False)
    kv = KVCacheManager(KVCacheConfig(
        num_layers=len(config.attention_layers), num_blocks=num_blocks, block_size=block_size,
        num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim, dtype=dtype, device=device), blocks)
    states = GDNStateManager(config, max_num_seqs, device=device, dtype=dtype)
    runner = HybridModelRunner(model, kv, states, device=device)
    scheduler = Scheduler(max_num_seqs, max_num_batched_tokens, blocks)
    return HybridEngine(scheduler, runner, Sampler())


def build_hybrid_engine(model_path, checkpoint_path, *, device="cuda", block_size=16,
                        num_blocks=64, max_num_seqs=1, max_num_batched_tokens=16,
                        gemm_backend="bn32", attention_backend="naive",
                        decode_graph=False, graph_max_blocks=4, graph_warmup_steps=3,
                        graph_max_window_steps=1, gemv_backend="baseline", graph_reuse=False):
    if graph_reuse and (not decode_graph or max_num_seqs != 1):
        raise ValueError("Graph reuse requires Decode Graph and one request slot")
    if gemv_backend not in GEMV_BACKENDS:
        raise ValueError(f"Unsupported INT4 GEMV backend: {gemv_backend}")
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Real INT4 checkpoint path requires CUDA; use tiny CPU tests for offline validation")
    # Fail before allocating large weights if dependencies/builds are unavailable.
    extension(GEMV_BACKENDS[gemv_backend])
    if gemv_backend in {"mlp_w4", "mlp_lm_w4", "mlp_gdn_w4", "mlp_gdn_out_w4", "mlp_gdn_out_q_w4", "decoder_w4", "decoder_down_vec4", "decoder_mlp_vec4", "decoder_mlp_head_vec4"}:
        extension("gemv_group128_w4")
    if gemv_backend in {"decoder_down_vec4", "decoder_mlp_vec4", "decoder_mlp_head_vec4"}:
        extension("gemv_group128_vec4")
    if gemm_backend == "ordered_prefill_gdn_ab":
        extension("ordered_gdn_ab")
        gemm_preflight_backend = "ordered_prefill_attention_qo"
    else:
        gemm_preflight_backend = gemm_backend
    if gemm_preflight_backend in {"ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64", "ordered_prefill_attention_qo"}:
        extension("ordered_bm64_bn32")
    if gemm_preflight_backend in {"ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64", "ordered_prefill_attention_qo"}:
        extension("ordered_bm32_bn32")
    if gemm_preflight_backend in {"ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64", "ordered_prefill_attention_qo"}:
        extension("ordered_bn32")
        extension("bn32")
    else:
        extension(gemm_preflight_backend)
    hf_gdn_ops()
    if attention_backend not in {"naive", "graph_paged"}:
        raise ValueError("Unknown attention backend")
    if decode_graph and attention_backend != "graph_paged":
        raise ValueError("Model-forward Decode Graph requires attention_backend='graph_paged'")
    attention = (NaivePagedAttentionBackend() if attention_backend == "naive"
                 else GraphPagedAttentionBackend())
    config = Qwen35Config.from_path(model_path)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, attention, gdn_backend="transformers")
    load_report = load_int4_weights(model, model_path, checkpoint_path, device=device,
                                    gemm_backend=gemm_backend, gemv_backend=gemv_backend,
                                    expected_quantized_modules=401)
    engine = assemble_hybrid_engine(model, config, device=device, block_size=block_size,
                                    num_blocks=num_blocks, max_num_seqs=max_num_seqs,
                                    max_num_batched_tokens=max_num_batched_tokens)
    if decode_graph:
        engine.model_runner.enable_decode_graph(
            max_blocks=graph_max_blocks, warmup_steps=graph_warmup_steps,
            max_window_steps=graph_max_window_steps, reuse=graph_reuse)
    engine.load_report = load_report
    engine.capabilities = {"execution": ("eager_prefill_graph_decode" if decode_graph else "eager"),
                           "int4_gemv": gemv_backend,
                           "attention": ("naive_paged_reference" if attention_backend == "naive"
                                         else "graph_paged_decode_reference"),
                           "paged_kv": True, "prefix_cache": False, "cuda_graph": bool(decode_graph),
                           "decode_graph_reuse": bool(graph_reuse),
                           "decode_window_capacity": graph_max_window_steps if decode_graph else 0,
                           "request_execution": "serial_within_batch", "gdn_backend": "transformers_5.22.2"}
    return engine, config
