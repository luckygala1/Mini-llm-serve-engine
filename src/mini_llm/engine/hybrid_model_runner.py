"""Explicit Eager and Graph Decode entry points with shared KV/GDN bookkeeping."""
from contextlib import contextmanager
import torch
from .model_runner import ModelRunner
from .prepared_batch import GraphDecodeBatch, GraphDecodeWindow, PreparedBatch


class HybridModelRunner(ModelRunner):
    def __init__(self, model, kv_cache_manager, gdn_states, device="cuda"):
        if kv_cache_manager.block_manager.enable_prefix_cache:
            raise ValueError("Hybrid prefix reuse requires GDN snapshots; disable it in v1")
        super().__init__(model, kv_cache_manager, device)
        self.gdn_states = gdn_states
        self._pending = None
        self._poisoned = False
        self.check_finite = False
        self.prefill_tail_tile = False
        self.decode_graph_enabled = False
        self.decode_graph_max_blocks = 0
        self.decode_graph_warmup_steps = 3
        self.decode_graph_max_window_steps = 1
        self._graph_sessions = {}
        self._idle_graph_session = None
        self._graph_release_fence = None
        self.decode_graph_reuse = False
        self.decode_graph_gdn_ab_stream = False
        self.decode_graph_stats = {"captures": 0, "replays": 0, "eager_fallbacks": 0,
                                   "windows": 0, "readbacks": 0, "discarded_tokens": 0, "reuses": 0}
        self._token_readback_host = None
        self._token_readback_event = None
        self._token_readback_pending = False
        self._token_readback_count = 0
        self._window_submitted = False
        self._window_readback_complete = False
        self._window_output_tokens = None

    def enable_decode_graph(self, *, max_blocks=4, warmup_steps=3, max_window_steps=1, reuse=False,
                            gdn_ab_stream=False):
        from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Decode Graph requires CUDA")
        if any(type(n) is not int or n <= 0 for n in (max_blocks, warmup_steps, max_window_steps)):
            raise ValueError("Graph bucket, warmup count and window capacity must be positive integers")
        if self._graph_sessions or self._pending is not None or self._token_readback_pending:
            raise RuntimeError("Configure Graph capacity before preparing/capturing requests")
        for layer in self.model.layers:
            if layer.kind == "full_attention" and not isinstance(layer.self_attn.backend, GraphPagedAttentionBackend):
                raise ValueError("Decode Graph requires graph_paged Attention")
        if reuse and self.gdn_states.capacity != 1:
            raise ValueError("Decode Graph reuse requires one GDN slot")
        if gdn_ab_stream:
            from mini_llm.models.qwen3_5.model import GatedDeltaNet

            gdn_layers = [layer for layer in self.model.modules() if isinstance(layer, GatedDeltaNet)]
            if not gdn_layers or any(layer.stacked_ab is None or not layer.fuse_ab_gates or
                                     layer.negative_exp_a is None for layer in gdn_layers):
                raise ValueError("GDN dual-stream Decode requires prepared fused B/A gates on every GDN layer")
        self.clear_decode_graph_cache()
        self.decode_graph_enabled = True
        self.decode_graph_gdn_ab_stream = gdn_ab_stream
        self.decode_graph_reuse = reuse
        self.decode_graph_max_blocks = max_blocks
        self.decode_graph_warmup_steps = warmup_steps
        self.decode_graph_max_window_steps = max_window_steps
        self._token_readback_host = None
        self._token_readback_event = None

    def clear_decode_graph_cache(self):
        """Release the idle captured graph before changing model or cache storage."""
        if self._graph_sessions or self._pending is not None or self._token_readback_pending:
            raise RuntimeError("Finish active Graph work before clearing the Graph cache")
        idle = self._idle_graph_session
        if idle is not None:
            idle.close()
            self._idle_graph_session = None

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
            count == 1 and not seq.is_finished and seq.num_uncomputed_tokens == 1
            and start >= seq.num_prompt_tokens
            and (start + 1 + block_size - 1) // block_size <= self.decode_graph_max_blocks
            and len(seq.block_table) <= self.decode_graph_max_blocks
        )

    def _prepare_request_state(self, scheduler_output, seq_map):
        """Validate the whole plan and acquire GDN slots for either execution path."""
        if self._poisoned or self._pending is not None or self._token_readback_pending:
            raise RuntimeError("Runner is failed or has an unexecuted batch; rebuild/abort explicitly")
        manager = self.kv_cache.block_manager
        if manager.enable_prefix_cache:
            raise RuntimeError("Hybrid prefix reuse requires GDN snapshots; keep it disabled")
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
        if self._graph_release_fence is not None:
            release_event, release_stream = self._graph_release_fence
            stream = torch.cuda.current_stream(self.device)
            if stream.cuda_stream != release_stream:
                stream.wait_event(release_event)
            self._graph_release_fence = None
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
            batch = self._build_graph_decode_batch(seq, start)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    def _build_graph_decode_batch(self, seq, start):
        manager = self.kv_cache.block_manager
        logical_block = start // manager.block_size
        if logical_block >= len(seq.block_table):
            raise RuntimeError("BlockManager failed to allocate the current logical KV block")
        return GraphDecodeBatch(
            seq_id=seq.seq_id, input_token_id=int(seq.token_ids[start]),
            position=start, seq_len=start + 1, context_len=start,
            initial_slot=seq.block_table[logical_block] * manager.block_size + start % manager.block_size,
            block_table=tuple(int(block_id) for block_id in seq.block_table),
            sample_seq_ids=(seq.seq_id,),
        )

    def prepare_graph_window(self, scheduler_output, seq_map, sampling_params=None, *, max_steps=4):
        """Reserve every KV page before submitting a bounded, single-request window."""
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if len(seq_map) != 1 or not self.can_use_decode_graph(scheduler_output, seq_map, sampling_params):
            raise ValueError("Graph window requires one active request in Greedy Decode")
        seq_id = next(iter(scheduler_output.num_scheduled_tokens))
        seq = seq_map[seq_id]
        manager = self.kv_cache.block_manager
        start = seq.num_computed_tokens
        # Future tokens are not yet on the CPU, but their maximum KV range is known.
        available_tokens = (len(seq.block_table) + len(manager.free_block_ids)) * manager.block_size
        count = min(max_steps, self.decode_graph_max_window_steps,
                    seq.max_new_tokens - len(seq.output_token_ids),
                    self.decode_graph_max_blocks * manager.block_size - start,
                    self.model.config.max_position_embeddings - start,
                    available_tokens - start)
        if count <= 0:
            raise RuntimeError("No remaining token/KV capacity for a Graph window")
        self._prepare_request_state(scheduler_output, seq_map)
        try:
            manager.ensure_capacity(seq, start + count)
            window = GraphDecodeWindow(self._build_graph_decode_batch(seq, start), count)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (window, {seq_id: (start, count)})
        self._window_submitted = False
        self._window_readback_complete = False
        self._window_output_tokens = None
        return window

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

    def _get_graph_session(self, batch):
        session = self._graph_sessions.get(batch.seq_id)
        if session is None:
            idle = self._idle_graph_session
            self._idle_graph_session = None
            if idle is not None:
                if (self.decode_graph_reuse and idle.model is self.model
                        and idle.kv_cache is self.kv_cache and idle.gdn_states is self.gdn_states
                        and idle.try_rebind(batch.seq_id, max_blocks=self.decode_graph_max_blocks,
                                            max_window_steps=self.decode_graph_max_window_steps,
                                            check_finite=self.check_finite)):
                    self._graph_sessions[batch.seq_id] = idle
                    self.decode_graph_stats["reuses"] += 1
                    return idle
                idle.close()
            from .cuda_graph_runner import DecodeGraphSession
            session = DecodeGraphSession(
                self.model, self.kv_cache, self.gdn_states, batch.seq_id,
                max_blocks=self.decode_graph_max_blocks, device=self.device,
                warmup_steps=self.decode_graph_warmup_steps,
                max_window_steps=self.decode_graph_max_window_steps,
                check_finite=self.check_finite, gdn_ab_stream=self.decode_graph_gdn_ab_stream,
            )
            session.capture(batch)
            self._graph_sessions[batch.seq_id] = session
            self.decode_graph_stats["captures"] += 1
        elif session.check_finite != self.check_finite:
            raise RuntimeError("Configure check_finite before Graph capture; finish the active request before changing it")
        return session

    @torch.inference_mode()
    def execute_eager(self, batch: PreparedBatch, sampling_params=None, *, sample_seq_ids=None) -> torch.Tensor:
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
                **({} if sample_seq_ids is None else {"sample_seq_ids": sample_seq_ids}),
            )
            self._check_logits(logits)
        return logits

    def execute_eager_for_sampling(self, batch: PreparedBatch, sampling_params):
        if self.prefill_tail_tile and not self.check_finite and any(batch.attention_metadata.is_prefill):
            return self.execute_eager(batch, sampling_params, sample_seq_ids=batch.sample_seq_ids)
        return super().execute_eager_for_sampling(batch, sampling_params)

    @torch.inference_mode()
    def execute_graph_decode(self, batch: GraphDecodeBatch, sampling_params=None):
        """Capture/replay the full Decode Graph and return (GPU logits, GPU tokens)."""
        with self._execution_guard(batch, GraphDecodeBatch):
            if sampling_params is None or sampling_params.temperature != 0:
                raise RuntimeError("GraphDecodeBatch only supports Greedy Sampling")
            session = self._get_graph_session(batch)
            logits, next_tokens = session.replay(batch)
            self.decode_graph_stats["replays"] += 1
            self._check_logits(logits)
        return logits, next_tokens

    @torch.inference_mode()
    def execute_graph_window(self, window: GraphDecodeWindow, sampling_params=None):
        """Submit all replays without host token reads; keep this plan pending."""
        if self._poisoned or self._pending is None or self._pending[0] is not window or self._window_submitted:
            raise RuntimeError("Graph window must execute its prepared plan exactly once")
        if not isinstance(window, GraphDecodeWindow):
            raise TypeError("This entry requires GraphDecodeWindow")
        try:
            if sampling_params is None or sampling_params.temperature != 0:
                raise RuntimeError("Graph windows only support Greedy Sampling")
            session = self._get_graph_session(window.first_batch)
            logits, tokens = session.replay_window(window.first_batch, num_steps=window.num_steps)
            if tokens.shape != (window.num_steps,) or tokens.dtype != torch.long:
                raise RuntimeError("Graph window did not save every sampled token")
            self._window_submitted = True
            self._window_output_tokens = tokens
            self.decode_graph_stats["replays"] += window.num_steps
            self.decode_graph_stats["windows"] += 1
        except Exception:
            self._poisoned = True
            raise
        return logits, tokens

    def complete_graph_window(self, window: GraphDecodeWindow):
        """Commit device history only after the entire window readback completed."""
        if (self._poisoned or self._pending is None or self._pending[0] is not window
                or not self._window_submitted or not self._window_readback_complete
                or self._token_readback_pending):
            raise RuntimeError("Graph window completion requires its completed readback exactly once")
        try:
            if self.check_finite:
                self._graph_sessions[window.first_batch.seq_id].check_window_finite()
            for seq_id, (start, count) in self._pending[1].items():
                self.gdn_states.commit(seq_id, start, count)
        except Exception:
            self._poisoned = True
            raise
        self._pending = None
        self._window_submitted = False
        self._window_readback_complete = False
        self._window_output_tokens = None

    def enqueue_graph_token_readback(self, tokens):
        """Enqueue D2H into reusable pinned memory; do not wait here."""
        if self._token_readback_host is None:
            if not torch.cuda.is_available() or not str(self.device).startswith("cuda"):
                raise RuntimeError("Pinned CUDA token readback requires a CUDA runner")
            self._token_readback_host = torch.empty(
                (self.decode_graph_max_window_steps,), dtype=torch.long, device="cpu", pin_memory=True)
            self._token_readback_event = torch.cuda.Event()
        if self._token_readback_pending:
            raise RuntimeError("Previous Graph token readback has not been consumed")
        if (tokens.ndim != 1 or not 0 < tokens.numel() <= self._token_readback_host.numel()
                or tokens.dtype != torch.long or tokens.device.type != "cuda"):
            raise ValueError("Expected CUDA int64 tokens within the configured window capacity")
        if self._pending is not None and isinstance(self._pending[0], GraphDecodeWindow):
            if not self._window_submitted or tokens is not self._window_output_tokens:
                raise RuntimeError("Read back the submitted window output before changing execution")
        self._token_readback_count = tokens.numel()
        self._token_readback_host[:self._token_readback_count].copy_(tokens, non_blocking=True)
        self._token_readback_event.record(torch.cuda.current_stream(self.device))
        self._token_readback_pending = True
        self.decode_graph_stats["readbacks"] += 1

    def wait_graph_token_readback(self):
        """Wait only when Python needs the token, then read pinned CPU memory."""
        if not self._token_readback_pending:
            raise RuntimeError("No pending Graph token readback")
        self._token_readback_event.synchronize()
        token_ids = self._token_readback_host[:self._token_readback_count].tolist()
        self._token_readback_pending = False
        self._token_readback_count = 0
        if self._window_submitted:
            self._window_readback_complete = True
        return token_ids

    def free_sequence(self, seq):
        if self._token_readback_pending or self._pending is not None:
            raise RuntimeError("Complete pending execution/readback before releasing request state")
        if seq.seq_id not in self.gdn_states.seq_to_slot:
            raise RuntimeError("Missing GDN request during resource release")
        session = self._graph_sessions.get(seq.seq_id)
        keep = self.decode_graph_reuse and seq.is_finished and session is not None
        if keep:
            session._check_live()
            if self._idle_graph_session is not None:
                raise RuntimeError("Single-slot Graph cache already contains a session")
        self._graph_sessions.pop(seq.seq_id, None)
        if session is not None and not keep:
            session.close()
        try:
            self.kv_cache.free_sequence(seq)
            self.gdn_states.release(seq.seq_id)
            if self.decode_graph_reuse:
                # The next Prefill must see the released slot's queued reset,
                # even when it runs on a different CUDA stream.
                stream = torch.cuda.current_stream(self.device)
                self._graph_release_fence = (stream.record_event(), stream.cuda_stream)
        except BaseException:
            if keep:
                session.close()
            raise
        if keep:
            self._idle_graph_session = session
