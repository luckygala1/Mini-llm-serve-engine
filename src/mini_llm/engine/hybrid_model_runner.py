"""Hybrid runner with a CPU-planned, GPU-executed single-request Graph path."""
import torch
from .model_runner import ModelRunner
from .prepared_batch import GraphDecodeBatch


class HybridModelRunner(ModelRunner):
    def __init__(self, model, kv_cache_manager, gdn_states, device="cuda"):
        if kv_cache_manager.block_manager.enable_prefix_cache:
            raise ValueError("Hybrid prefix reuse requires GDN snapshots; disable it in v1")
        super().__init__(model, kv_cache_manager, device)
        self.gdn_states = gdn_states
        self._pending = None
        self._poisoned = False
        self.check_finite = False
        self.decode_graph_enabled = False
        self.decode_graph_max_blocks = 0
        self.decode_graph_warmup_steps = 3
        self._graph_sessions = {}
        self.decode_graph_stats = {"captures": 0, "replays": 0, "eager_fallbacks": 0}
        self._graph_sampled_tokens = None
        self._token_readback_host = None
        self._token_readback_event = None
        self._token_readback_pending = False

    def enable_decode_graph(self, *, max_blocks=4, warmup_steps=3):
        from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Decode Graph requires CUDA")
        if max_blocks <= 0 or warmup_steps <= 0:
            raise ValueError("Graph bucket and warmup count must be positive")
        for layer in self.model.layers:
            if layer.kind == "full_attention" and not isinstance(layer.self_attn.backend, GraphPagedAttentionBackend):
                raise ValueError("Decode Graph requires graph_paged Attention")
        self.decode_graph_enabled = True
        self.decode_graph_max_blocks = max_blocks
        self.decode_graph_warmup_steps = warmup_steps

    def prepare_graph_inputs(self, seq_id, seq):
        """Build a CPU-only GraphDecodeBatch after allocating required physical KV blocks."""
        manager = self.kv_cache.block_manager
        start = seq.num_computed_tokens
        end = start + 1
        manager.ensure_capacity(seq, end)
        logical_block = start // manager.block_size
        if logical_block >= len(seq.block_table):
            raise RuntimeError("BlockManager failed to allocate the current logical KV block")
        physical_block = seq.block_table[logical_block]
        initial_slot = physical_block * manager.block_size + start % manager.block_size
        return GraphDecodeBatch(
            seq_id=seq_id,
            input_token_id=int(seq.token_ids[start]),
            position=start,
            seq_len=end,
            context_len=start,
            initial_slot=initial_slot,
            block_table=tuple(int(block_id) for block_id in seq.block_table),
            sample_seq_ids=(seq_id,),
        )

    def _execute_model(self, batch, sampling_params=None):
        plan = self._pending[1]
        if isinstance(batch, GraphDecodeBatch):
            if sampling_params is None or sampling_params.temperature != 0:
                raise RuntimeError("GraphDecodeBatch only supports Greedy Sampling")
            request_id = batch.seq_id
            session = self._graph_sessions.get(request_id)
            if session is None:
                from .cuda_graph_runner import DecodeGraphSession
                session = DecodeGraphSession(
                    self.model, self.kv_cache, self.gdn_states, request_id,
                    max_blocks=self.decode_graph_max_blocks, device=self.device,
                    warmup_steps=self.decode_graph_warmup_steps,
                )
                session.capture(batch)
                self._graph_sessions[request_id] = session
                self.decode_graph_stats["captures"] += 1
            logits, next_tokens = session.replay(batch)
            self._graph_sampled_tokens = next_tokens
            self.decode_graph_stats["replays"] += 1
            return logits

        if self.decode_graph_enabled:
            self.decode_graph_stats["eager_fallbacks"] += 1
            for seq_id in plan:
                session = self._graph_sessions.get(seq_id)
                if session is not None:
                    session.invalidate_feedback()
        return self.model(input_ids=batch.input_ids, positions=batch.positions,
                          attention_metadata=batch.attention_metadata, kv_cache=self.kv_cache,
                          gdn_states=self.gdn_states)

    def prepare_inputs(self, scheduler_output, seq_map, sampling_params=None):
        if self._poisoned or self._pending is not None:
            raise RuntimeError("Runner is failed or has an unexecuted batch; rebuild/abort explicitly")
        manager = self.kv_cache.block_manager
        required, new_ids, plan = 0, [], {}
        graph_candidate = (
            self.decode_graph_enabled and sampling_params is not None
            and sampling_params.temperature == 0
            and len(scheduler_output.num_scheduled_tokens) == 1
        )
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
                    raise RuntimeError("New GDN request cannot start after a skipped history")
                new_ids.append(seq_id)
            elif self.gdn_states.processed_tokens[seq_id] != start:
                raise RuntimeError("GDN and Scheduler histories differ")
            plan[seq_id] = (start, n)
            if n != 1 or start < seq.num_prompt_tokens:
                graph_candidate = False
            if (end + manager.block_size - 1) // manager.block_size > self.decode_graph_max_blocks:
                graph_candidate = False
        if required > len(manager.free_block_ids) or len(new_ids) > len(self.gdn_states.free_slots):
            raise RuntimeError("Insufficient KV/GDN capacity; preemption is not implemented")
        for seq_id, (start, _) in plan.items():
            self.gdn_states.acquire(seq_id, start)
        try:
            if graph_candidate:
                seq_id = next(iter(plan))
                batch = self.prepare_graph_inputs(seq_id, seq_map[seq_id])
            else:
                batch = super().prepare_inputs(scheduler_output, seq_map)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    def take_graph_sampled_tokens(self):
        tokens = self._graph_sampled_tokens
        self._graph_sampled_tokens = None
        return tokens

    def enqueue_graph_token_readback(self, tokens):
        """Enqueue D2H into reusable pinned memory; do not wait here."""
        if self._token_readback_host is None:
            if not torch.cuda.is_available() or not str(self.device).startswith("cuda"):
                raise RuntimeError("Pinned CUDA token readback requires a CUDA runner")
            self._token_readback_host = torch.empty((1,), dtype=torch.long, device="cpu", pin_memory=True)
            self._token_readback_event = torch.cuda.Event()
        if self._token_readback_pending:
            raise RuntimeError("Previous Graph token readback has not been consumed")
        if tokens.shape != (1,) or tokens.dtype != torch.long or tokens.device.type != "cuda":
            raise ValueError("Expected one CUDA int64 token")
        self._token_readback_host.copy_(tokens, non_blocking=True)
        self._token_readback_event.record(torch.cuda.current_stream(self.device))
        self._token_readback_pending = True

    def wait_graph_token_readback(self):
        """Wait only when Python needs the token, then read pinned CPU memory."""
        if not self._token_readback_pending:
            raise RuntimeError("No pending Graph token readback")
        self._token_readback_event.synchronize()
        token_id = int(self._token_readback_host[0])
        self._token_readback_pending = False
        return [token_id]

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
            self._poisoned = True
            raise
        self._pending = None
        return logits

    def free_sequence(self, seq):
        if seq.seq_id not in self.gdn_states.seq_to_slot:
            raise RuntimeError("Missing GDN request during resource release")
        session = self._graph_sessions.pop(seq.seq_id, None)
        if session is not None:
            session.close()
        self.kv_cache.free_sequence(seq)
        self.gdn_states.release(seq.seq_id)
