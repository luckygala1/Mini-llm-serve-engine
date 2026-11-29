"""One captured Decode step, replayed in bounded single-request windows."""
from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from .cuda_graph_inputs import StaticDecodeInputs
from .prepared_batch import GraphDecodeBatch

if TYPE_CHECKING:
    from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM


class DecodeStateSnapshot:
    """Snapshot the current physical KV write slot and this request's GDN state."""
    @torch.inference_mode()
    def __init__(self, kv_cache, gdn_states, seq_id: int, slot_mapping: torch.Tensor):
        if slot_mapping.shape != (1,) or slot_mapping.dtype != torch.long:
            raise ValueError("Expected one physical KV slot in int64 slot_mapping")
        if seq_id not in gdn_states.seq_to_slot:
            raise RuntimeError("Cannot snapshot a request without a GDN slot")
        self.kv_cache = kv_cache
        self.gdn_states = gdn_states
        self.seq_id = seq_id
        self.gdn_slot = gdn_states.seq_to_slot[seq_id]
        self.kv_slot = slot_mapping.detach().clone()
        self.flat_k = kv_cache.k_cache.flatten(1, 2)
        self.flat_v = kv_cache.v_cache.flatten(1, 2)
        self.saved_k = self.flat_k.index_select(1, self.kv_slot)
        self.saved_v = self.flat_v.index_select(1, self.kv_slot)
        self.conv = gdn_states.conv[self.gdn_slot]
        self.recurrent = gdn_states.recurrent[self.gdn_slot]
        self.saved_conv = self.conv.clone()
        self.saved_recurrent = self.recurrent.clone()
        self.saved_flags = {layer: state.initialized for layer, state in gdn_states._views[seq_id].items()}
        self.pointers = (kv_cache.k_cache.data_ptr(), kv_cache.v_cache.data_ptr(),
                         gdn_states.conv.data_ptr(), gdn_states.recurrent.data_ptr())

    @torch.inference_mode()
    def restore(self):
        if self.gdn_states.seq_to_slot.get(self.seq_id) != self.gdn_slot:
            raise RuntimeError("GDN slot changed during Graph preparation")
        current = (self.kv_cache.k_cache.data_ptr(), self.kv_cache.v_cache.data_ptr(),
                   self.gdn_states.conv.data_ptr(), self.gdn_states.recurrent.data_ptr())
        if current != self.pointers:
            raise RuntimeError("A persistent KV/GDN pool was reallocated")
        self.flat_k.index_copy_(1, self.kv_slot, self.saved_k)
        self.flat_v.index_copy_(1, self.kv_slot, self.saved_v)
        self.conv.copy_(self.saved_conv)
        self.recurrent.copy_(self.saved_recurrent)
        for layer, flag in self.saved_flags.items():
            self.gdn_states._views[self.seq_id][layer].initialized = flag


class DecodeGraphSession:
    """One request-bound Graph; all model inputs and outputs reuse fixed storage."""
    def __init__(self, model: Qwen35ForCausalLM, kv_cache, gdn_states, request_id: int, *,
                 max_blocks: int, device="cuda", warmup_steps: int = 3,
                 max_window_steps: int = 1, check_finite: bool = False, gdn_ab_stream: bool = False):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DecodeGraphSession requires CUDA")
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be positive")
        if isinstance(max_window_steps, bool) or not isinstance(max_window_steps, int) or max_window_steps < 1:
            raise ValueError("max_window_steps must be a positive integer")
        self.request_id = request_id
        self.model = model
        self.kv_cache = kv_cache
        self.gdn_states = gdn_states
        self.gdn_slot = gdn_states.seq_to_slot[request_id]
        self.block_size = kv_cache.config.block_size
        self.static_inputs = StaticDecodeInputs(request_id, max_blocks, device=device)
        self.warmup_steps = warmup_steps
        self.max_window_steps = max_window_steps
        self.check_finite = check_finite
        # Every replay writes a different element. Keeping several references to
        # static_next_tokens would instead keep aliases of the final token.
        self.output_tokens = torch.empty(max_window_steps, dtype=torch.long, device=self.device)
        self.output_cursor = torch.zeros(1, dtype=torch.long, device=self.device)
        self.window_finite = (torch.ones((), dtype=torch.bool, device=self.device)
                              if check_finite else None)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self.static_next_tokens: torch.Tensor | None = None
        self.feedback_ready = False
        self.expected_next_position: int | None = None
        self.owner_stream_id: int | None = None
        self._captured_storage = None
        self.capture_stream = None
        self.gdn_ab_stream = torch.cuda.Stream(device=self.device) if gdn_ab_stream else None
        self.closed = False

    def _check_live(self):
        if self.closed or self.gdn_states.seq_to_slot.get(self.request_id) != self.gdn_slot:
            raise RuntimeError("Graph Session is closed or its GDN request slot changed")
        if self.owner_stream_id is not None:
            if torch.cuda.current_stream(self.device).cuda_stream != self.owner_stream_id:
                raise RuntimeError("Graph Replay must use the captured owner CUDA stream")

    def _pool_addresses(self):
        return (self.kv_cache.k_cache.data_ptr(), self.kv_cache.v_cache.data_ptr(),
                self.gdn_states.conv.data_ptr(), self.gdn_states.recurrent.data_ptr())

    def try_rebind(self, request_id: int, *, max_blocks: int, max_window_steps: int,
                   check_finite: bool) -> bool:
        """Bind a drained graph to a newly prefilled request in the captured GDN slot."""
        if (self.closed or self.graph is None
                or self._captured_storage != self._pool_addresses()
                or self.static_inputs.block_table.shape[1] != max_blocks
                or self.max_window_steps != max_window_steps or self.check_finite != check_finite
                or self.gdn_states.seq_to_slot.get(request_id) != self.gdn_slot
                or torch.cuda.current_stream(self.device).cuda_stream != self.owner_stream_id):
            return False
        if not all(state.initialized for state in self.gdn_states._views[request_id].values()):
            return False
        self.request_id = request_id
        self.static_inputs.rebind(request_id)
        self.invalidate_feedback()
        return True

    def _run_model_with_static_inputs(self):
        stream = {"gdn_ab_stream": self.gdn_ab_stream} if self.gdn_ab_stream is not None else {}
        return self.model.forward_decode_token(
            input_ids=self.static_inputs.input_ids,
            positions=self.static_inputs.positions,
            metadata=self.static_inputs.metadata,
            kv_cache=self.kv_cache,
            gdn_states=self.gdn_states,
            request_id=self.request_id,
            **stream,
        )

    def _update_slot_mapping(self):
        inputs = self.static_inputs
        logical_block = torch.div(
            inputs.positions, self.block_size, rounding_mode="floor"
        ).to(torch.long).view(1, 1)
        physical_block = inputs.block_table.gather(1, logical_block).view(1).to(torch.long)
        offset = torch.remainder(inputs.positions, self.block_size).to(torch.long)
        inputs.slot_mapping.copy_(physical_block * self.block_size + offset)

    def _run_decode_step_static(self):
        self._update_slot_mapping()
        logits = self._run_model_with_static_inputs()
        next_tokens = logits.argmax(dim=-1)
        self.output_tokens.index_copy_(0, self.output_cursor, next_tokens)
        self.output_cursor.add_(1)
        if self.window_finite is not None:
            self.window_finite.logical_and_(torch.isfinite(logits).all())
        self.static_inputs.input_ids.copy_(next_tokens)
        self.static_inputs.positions.add_(1)
        self.static_inputs.seq_lens.add_(1)
        self.static_inputs.context_lens.add_(1)
        return logits, next_tokens

    def _reset_window_outputs(self):
        self.output_cursor.zero_()
        if self.window_finite is not None:
            self.window_finite.fill_(True)

    def _warmup_static(self):
        # Warm up kernels without advancing the logical Decode position/token.
        self._update_slot_mapping()
        logits = self._run_model_with_static_inputs()
        next_tokens = logits.argmax(dim=-1)
        self.output_tokens.index_copy_(0, self.output_cursor, next_tokens)
        if self.window_finite is not None:
            self.window_finite.logical_and_(torch.isfinite(logits).all())

    @torch.inference_mode()
    def capture(self, first_decode_batch: GraphDecodeBatch):
        self._check_live()
        if self.graph is not None:
            raise RuntimeError("This request's Graph has already been captured")
        if not all(state.initialized for state in self.gdn_states._views[self.request_id].values()):
            raise RuntimeError("Prefill must initialize every GDN layer before Graph capture")
        self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                            block_size=self.block_size)
        self._reset_window_outputs()
        owner = torch.cuda.current_stream(self.device)
        snapshot = DecodeStateSnapshot(self.kv_cache, self.gdn_states, self.request_id,
                                       self.static_inputs.slot_mapping)
        side = torch.cuda.Stream(device=self.device)
        try:
            side.wait_stream(owner)
            with torch.cuda.stream(side):
                for _ in range(self.warmup_steps):
                    self._warmup_static()
            owner.wait_stream(side)
            owner.synchronize()
            snapshot.restore()
            self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                                block_size=self.block_size)
            self._reset_window_outputs()
            owner.synchronize()

            side.wait_stream(owner)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                logits, next_tokens = self._run_decode_step_static()
            owner.wait_stream(side)
            owner.synchronize()
            snapshot.restore()
            self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                                block_size=self.block_size)
            self._reset_window_outputs()
            owner.synchronize()

            self.graph = graph
            self.static_logits = logits
            self.static_next_tokens = next_tokens
            self.feedback_ready = False
            self.expected_next_position = None
            self.capture_stream = side
            self.owner_stream_id = owner.cuda_stream
            self._captured_storage = self._pool_addresses()
        except BaseException:
            try:
                owner.wait_stream(side)
                owner.synchronize()
                snapshot.restore()
                self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                                    block_size=self.block_size)
                self._reset_window_outputs()
                owner.synchronize()
            except Exception:
                pass
            raise

    def invalidate_feedback(self):
        self.feedback_ready = False
        self.expected_next_position = None

    @torch.inference_mode()
    def replay(self, batch: GraphDecodeBatch):
        """Compatibility entry for one token; the window entry owns preparation."""
        self.replay_window(batch, num_steps=1)
        return self.static_logits, self.static_next_tokens

    @torch.inference_mode()
    def replay_window(self, batch: GraphDecodeBatch, num_steps: int):
        """Queue consecutive autoregressive steps with one input-table upload.

        Returned outputs borrow Session storage until its next replay. The caller
        must copy/consume them and finish the readback before reusing that storage.
        There is no token read, CPU sampling or synchronization inside the loop.
        """
        self._check_live()
        if self.graph is None or self.static_logits is None or self.static_next_tokens is None:
            raise RuntimeError("Graph capture must succeed before replay")
        if (isinstance(num_steps, bool) or not isinstance(num_steps, int)
                or not 1 <= num_steps <= self.max_window_steps):
            raise ValueError("Window length exceeds the Session's output capacity")
        end = batch.position + num_steps
        if batch.position < 0 or end > self.static_inputs.block_table.shape[1] * self.block_size:
            raise ValueError("Decode window exceeds the captured context bucket")
        if end > self.model.config.max_position_embeddings:
            raise ValueError("Decode window exceeds model position capacity")
        needed_blocks = (end + self.block_size - 1) // self.block_size
        if needed_blocks > len(batch.block_table):
            raise ValueError("All Decode window KV blocks must be reserved before replay")
        if any(block < 0 or block >= self.kv_cache.config.num_blocks for block in batch.block_table):
            raise ValueError("Decode window contains an invalid physical KV block")
        if self.feedback_ready and batch.position != self.expected_next_position:
            raise RuntimeError("Graph feedback position is discontinuous; invalidate it before resuming")
        self.static_inputs.load_graph_batch(batch, initialize_state=not self.feedback_ready,
                                            block_size=self.block_size)
        self._reset_window_outputs()
        for _ in range(num_steps):
            self.graph.replay()
        self.feedback_ready = True
        self.expected_next_position = end
        return self.static_logits, self.output_tokens[:num_steps]

    def check_window_finite(self):
        """Diagnostic-only host check, called after the window completion event.

        The flag accumulates all steps, rather than checking only final logits.
        Disable the captured reductions and this host read for timing runs.
        """
        self._check_live()
        if self.window_finite is None:
            raise RuntimeError("Window finite checking must be enabled before Graph capture")
        if not bool(self.window_finite):
            raise RuntimeError("Nonfinite model logits in Decode window")

    def close(self):
        if not self.closed:
            if self.graph is not None:
                torch.cuda.synchronize(self.device)
            self.closed = True
            self.graph = None
            self.static_logits = None
            self.static_next_tokens = None
            self.feedback_ready = False
            self.expected_next_position = None
            self.capture_stream = None
            self.gdn_ab_stream = None
