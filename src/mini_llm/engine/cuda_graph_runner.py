"""CUDA Graph execution for a single-request, single-token Decode step."""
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
                 max_blocks: int, device="cuda", warmup_steps: int = 3):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DecodeGraphSession requires CUDA")
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be positive")
        self.request_id = request_id
        self.model = model
        self.kv_cache = kv_cache
        self.gdn_states = gdn_states
        self.gdn_slot = gdn_states.seq_to_slot[request_id]
        self.block_size = kv_cache.config.block_size
        self.static_inputs = StaticDecodeInputs(request_id, max_blocks, device=device)
        self.warmup_steps = warmup_steps
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self.static_next_tokens: torch.Tensor | None = None
        self.feedback_ready = False
        self.owner_stream_id: int | None = None
        self.capture_stream = None
        self.closed = False

    def _check_live(self):
        if self.closed or self.gdn_states.seq_to_slot.get(self.request_id) != self.gdn_slot:
            raise RuntimeError("Graph Session is closed or its GDN request slot changed")
        if self.owner_stream_id is not None:
            if torch.cuda.current_stream(self.device).cuda_stream != self.owner_stream_id:
                raise RuntimeError("Graph Replay must use the captured owner CUDA stream")

    def _run_model_with_static_inputs(self):
        return self.model.forward_decode_token(
            input_ids=self.static_inputs.input_ids,
            positions=self.static_inputs.positions,
            metadata=self.static_inputs.metadata,
            kv_cache=self.kv_cache,
            gdn_states=self.gdn_states,
            request_id=self.request_id,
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
        self.static_inputs.input_ids.copy_(next_tokens)
        self.static_inputs.positions.add_(1)
        self.static_inputs.seq_lens.add_(1)
        self.static_inputs.context_lens.add_(1)
        return logits, next_tokens

    def _warmup_static(self):
        # Warm up kernels without advancing the logical Decode position/token.
        self._update_slot_mapping()
        logits = self._run_model_with_static_inputs()
        logits.argmax(dim=-1)

    @torch.inference_mode()
    def capture(self, first_decode_batch: GraphDecodeBatch):
        self._check_live()
        if self.graph is not None:
            raise RuntimeError("This request's Graph has already been captured")
        if not all(state.initialized for state in self.gdn_states._views[self.request_id].values()):
            raise RuntimeError("Prefill must initialize every GDN layer before Graph capture")
        self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                            block_size=self.block_size)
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
            owner.synchronize()

            self.graph = graph
            self.static_logits = logits
            self.static_next_tokens = next_tokens
            self.feedback_ready = False
            self.capture_stream = side
            self.owner_stream_id = owner.cuda_stream
        except BaseException:
            try:
                owner.wait_stream(side)
                owner.synchronize()
                snapshot.restore()
                self.static_inputs.load_graph_batch(first_decode_batch, initialize_state=True,
                                                    block_size=self.block_size)
                owner.synchronize()
            except Exception:
                pass
            raise

    def invalidate_feedback(self):
        self.feedback_ready = False

    @torch.inference_mode()
    def replay(self, batch: GraphDecodeBatch):
        self._check_live()
        if self.graph is None or self.static_logits is None or self.static_next_tokens is None:
            raise RuntimeError("Graph capture must succeed before replay")
        self.static_inputs.load_graph_batch(batch, initialize_state=not self.feedback_ready,
                                            block_size=self.block_size)
        self.graph.replay()
        self.feedback_ready = True
        return self.static_logits, self.static_next_tokens

    def close(self):
        if not self.closed:
            if self.graph is not None:
                torch.cuda.synchronize(self.device)
            self.closed = True
            self.graph = None
            self.static_logits = None
            self.static_next_tokens = None
            self.feedback_ready = False
            self.capture_stream = None
