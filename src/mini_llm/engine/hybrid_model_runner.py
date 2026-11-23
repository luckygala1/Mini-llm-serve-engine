"""Explicit Eager and Graph Decode entry points with shared KV/GDN bookkeeping."""
from contextlib import contextmanager
import torch
from .model_runner import ModelRunner
from .prepared_batch import GraphDecodeBatch, PreparedBatch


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

    def can_use_decode_graph(self, scheduler_output, seq_map, sampling_params=None) -> bool:
        """CPU-only eligibility query; does not allocate resources or prepare a batch."""
        if (
            not self.decode_graph_enabled or sampling_params is None
            or sampling_params.temperature != 0
            or len(scheduler_output.num_scheduled_tokens) != 1
        ):
            return False
        seq_id, count = next(iter(scheduler_output.num_scheduled_tokens.items()))
        seq = seq_map[seq_id]
        start = seq.num_computed_tokens
        block_size = self.kv_cache.block_manager.block_size
        return (
            count == 1 and start >= seq.num_prompt_tokens
            and (start + 1 + block_size - 1) // block_size <= self.decode_graph_max_blocks
        )

    def _prepare_request_state(self, scheduler_output, seq_map):
        """Validate the whole plan and acquire GDN slots for either execution path."""
        if self._poisoned or self._pending is not None:
            raise RuntimeError("Runner is failed or has an unexecuted batch; rebuild/abort explicitly")
        manager = self.kv_cache.block_manager
        required, new_ids, plan = 0, [], {}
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
        if required > len(manager.free_block_ids) or len(new_ids) > len(self.gdn_states.free_slots):
            raise RuntimeError("Insufficient KV/GDN capacity; preemption is not implemented")
        try:
            for seq_id, (start, _) in plan.items():
                self.gdn_states.acquire(seq_id, start)
        except Exception:
            self._poisoned = True
            raise
        return plan

    def prepare_eager(self, scheduler_output, seq_map, sampling_params=None) -> PreparedBatch:
        """Prepare tensor inputs for a direct model call; never selects Graph execution."""
        plan = self._prepare_request_state(scheduler_output, seq_map)
        try:
            batch = super().prepare_eager(scheduler_output, seq_map, sampling_params)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    def prepare_graph_decode(self, scheduler_output, seq_map, sampling_params=None) -> GraphDecodeBatch:
        """Prepare one CPU Graph plan; an ineligible request must use prepare_eager()."""
        if not self.can_use_decode_graph(scheduler_output, seq_map, sampling_params):
            raise ValueError("Graph Decode requires enabled single-request greedy Decode within the bucket")
        plan = self._prepare_request_state(scheduler_output, seq_map)
        seq_id = next(iter(plan))
        seq = seq_map[seq_id]
        manager = self.kv_cache.block_manager
        start, count = plan[seq_id]
        end = start + count
        try:
            manager.ensure_capacity(seq, end)
            logical_block = start // manager.block_size
            if logical_block >= len(seq.block_table):
                raise RuntimeError("BlockManager failed to allocate the current logical KV block")
            physical_block = seq.block_table[logical_block]
            initial_slot = physical_block * manager.block_size + start % manager.block_size
            batch = GraphDecodeBatch(
                seq_id=seq_id,
                input_token_id=int(seq.token_ids[start]),
                position=start,
                seq_len=end,
                context_len=start,
                initial_slot=initial_slot,
                block_table=tuple(int(block_id) for block_id in seq.block_table),
                sample_seq_ids=(seq_id,),
            )
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    @contextmanager
    def _execution_guard(self, batch, expected_type):
        """Share exactly-once checks, failure poisoning and GDN progress commits."""
        if self._poisoned or self._pending is None or self._pending[0] is not batch:
            raise RuntimeError("Execution must consume this Runner's prepared batch exactly once")
        if not isinstance(batch, expected_type):
            raise TypeError(f"This execution entry requires {expected_type.__name__}")
        try:
            yield
            for seq_id, (start, count) in self._pending[1].items():
                self.gdn_states.commit(seq_id, start, count)
        except Exception:
            self._poisoned = True
            raise
        self._pending = None

    def _check_logits(self, logits):
        if self.check_finite and not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Nonfinite model logits")

    @torch.inference_mode()
    def execute_eager(self, batch: PreparedBatch, sampling_params=None) -> torch.Tensor:
        """Run the model directly and return logits; sampling belongs to the engine."""
        with self._execution_guard(batch, PreparedBatch):
            if self.decode_graph_enabled:
                self.decode_graph_stats["eager_fallbacks"] += 1
                for seq_id in self._pending[1]:
                    session = self._graph_sessions.get(seq_id)
                    if session is not None:
                        session.invalidate_feedback()
            logits = self.model(
                input_ids=batch.input_ids, positions=batch.positions,
                attention_metadata=batch.attention_metadata, kv_cache=self.kv_cache,
                gdn_states=self.gdn_states,
            )
            self._check_logits(logits)
        return logits

    @torch.inference_mode()
    def execute_graph_decode(self, batch: GraphDecodeBatch, sampling_params=None):
        """Capture/replay the full Decode Graph and return (GPU logits, GPU tokens)."""
        with self._execution_guard(batch, GraphDecodeBatch):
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
            self.decode_graph_stats["replays"] += 1
            self._check_logits(logits)
        return logits, next_tokens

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

    def free_sequence(self, seq):
        if seq.seq_id not in self.gdn_states.seq_to_slot:
            raise RuntimeError("Missing GDN request during resource release")
        session = self._graph_sessions.pop(seq.seq_id, None)
        if session is not None:
            session.close()
        self.kv_cache.free_sequence(seq)
        self.gdn_states.release(seq.seq_id)
