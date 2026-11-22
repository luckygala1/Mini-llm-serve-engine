"""Opt-in Runner; the original Qwen2.5 Runner remains unchanged."""
import torch
from .model_runner import ModelRunner


class HybridModelRunner(ModelRunner):
    def __init__(self, model, kv_cache_manager, gdn_states, device="cuda"):
        if kv_cache_manager.block_manager.enable_prefix_cache:
            raise ValueError("Hybrid prefix reuse requires GDN snapshots; disable it in v1")
        super().__init__(model, kv_cache_manager, device)
        self.gdn_states = gdn_states
        self._pending = None
        self._poisoned = False
        self.check_finite = False
        # Graph is opt-in and never changes the Qwen2.5 runner.
        self.decode_graph_enabled = False
        self.decode_graph_max_blocks = 0
        self.decode_graph_warmup_steps = 3
        self._graph_sessions = {}
        self.decode_graph_stats = {"captures": 0, "replays": 0, "eager_fallbacks": 0}
        self._graph_sampled_tokens = None

    def enable_decode_graph(self, *, max_blocks=4, warmup_steps=3):
        """Enable Graph for eligible single-token model forwards; other work stays eager."""
        from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Model-forward Decode Graph requires CUDA")
        if max_blocks <= 0 or warmup_steps <= 0:
            raise ValueError("Graph bucket width and warmup count must be positive")
        for layer in self.model.layers:
            if (layer.kind == "full_attention" and
                    not isinstance(layer.self_attn.backend, GraphPagedAttentionBackend)):
                raise ValueError("Model-forward Decode Graph requires graph_paged Attention")
        self.decode_graph_enabled = True
        self.decode_graph_max_blocks = max_blocks
        self.decode_graph_warmup_steps = warmup_steps

    def _execute_model(self, batch, sampling_params=None):
        """Choose eager model execution or Graph replay, returning logits in both cases."""
        plan = self._pending[1]
        # Only one request, one already-prefilled decode token can be captured.
        use_graph = (
            self.decode_graph_enabled
            and len(plan) == 1
            and next(iter(plan.values()))[1] == 1
            and batch.attention_metadata.is_prefill == [False]
            and batch.attention_metadata.block_table.shape[1] <= self.decode_graph_max_blocks
            and sampling_params is not None
            and sampling_params.temperature == 0
        )
        if not use_graph:
            if self.decode_graph_enabled:
                self.decode_graph_stats["eager_fallbacks"] += 1
                for seq_id in plan:
                    session = self._graph_sessions.get(seq_id)
                    if session is not None:
                        session.invalidate_feedback()
            return self.model(input_ids=batch.input_ids, positions=batch.positions,
                              attention_metadata=batch.attention_metadata, kv_cache=self.kv_cache,
                              gdn_states=self.gdn_states)
        request_id = next(iter(plan))
        session = self._graph_sessions.get(request_id)
        if session is None:
            from .cuda_graph_runner import DecodeGraphSession
            session = DecodeGraphSession(
                self.model, self.kv_cache, self.gdn_states, request_id,
                max_blocks=self.decode_graph_max_blocks, device=self.device,
                warmup_steps=self.decode_graph_warmup_steps,
            )
            session.capture(batch)
            logits, next_tokens = session.replay(batch)
            self._graph_sessions[request_id] = session
            self.decode_graph_stats["captures"] += 1
        else:
            logits, next_tokens = session.replay(batch)
        self._graph_sampled_tokens = next_tokens
        self.decode_graph_stats["replays"] += 1
        return logits

    def prepare_inputs(self, scheduler_output, seq_map):
        if self._poisoned or self._pending is not None:
            raise RuntimeError("Runner is failed or has an unexecuted batch; rebuild/abort explicitly")
        manager = self.kv_cache.block_manager
        required, new_ids = 0, []
        plan = {}
        for seq_id, n in scheduler_output.num_scheduled_tokens.items():
            seq = seq_map[seq_id]
            start, end = seq.num_computed_tokens, seq.num_computed_tokens + n
            if n <= 0 or end > seq.num_tokens or seq.num_cached_tokens:
                raise ValueError("Invalid/skipped-prefix hybrid batch")
            if end > self.model.config.max_position_embeddings:
                raise ValueError("Request exceeds model position capacity")
            required += max(0, (end + manager.block_size - 1) // manager.block_size - len(seq.block_table))
            if seq_id not in self.gdn_states.seq_to_slot:
                if start:
                    raise RuntimeError("New GDN request cannot start after a skipped prefix")
                new_ids.append(seq_id)
            elif self.gdn_states.processed_tokens[seq_id] != start:
                raise RuntimeError("GDN and Scheduler histories differ")
            plan[seq_id] = (start, n)
        if required > len(manager.free_block_ids) or len(new_ids) > len(self.gdn_states.free_slots):
            raise RuntimeError("Insufficient KV/GDN capacity; preemption is not implemented")
        for seq_id, (start, _) in plan.items():
            self.gdn_states.acquire(seq_id, start)
        try:
            batch = super().prepare_inputs(scheduler_output, seq_map)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    def take_graph_sampled_tokens(self):
        """Consume the GPU token produced by the most recent Graph execution."""
        tokens = self._graph_sampled_tokens
        self._graph_sampled_tokens = None
        return tokens

    @torch.inference_mode()
    def execute(self, batch, sampling_params=None):
        if self._poisoned or self._pending is None or self._pending[0] is not batch:
            raise RuntimeError("execute must consume this Runner's prepared batch exactly once")
        self._graph_sampled_tokens = None
        try:
            logits = self._execute_model(batch, sampling_params)
            if self.check_finite and not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Nonfinite model logits")
            for seq_id, (start, count) in self._pending[1].items():
                self.gdn_states.commit(seq_id, start, count)
        except Exception:
            # A partially executed model may already have modified per-layer states.
            self._poisoned = True
            raise
        self._pending = None
        return logits

    def free_sequence(self, seq):
        if seq.seq_id not in self.gdn_states.seq_to_slot:
            raise RuntimeError("Missing GDN request during resource release")
        session = self._graph_sessions.pop(seq.seq_id, None)
        if session is not None:
            session.close()  # Replay cannot race with a recycled GDN/KV slot.
        self.kv_cache.free_sequence(seq)
        self.gdn_states.release(seq.seq_id)
