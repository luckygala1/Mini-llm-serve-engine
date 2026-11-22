"""CUDA Graph capture/replay for one token's complete model forward.

This is an opt-in execution adapter. Scheduling, sampling and progress commits
stay outside the captured graph. A session is tied to one GDN request slot and
one owner CUDA stream; it is not transferable to another request or stream.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .cuda_graph_inputs import StaticDecodeInputs

if TYPE_CHECKING:
    from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM


class DecodeStateSnapshot:
    """Save all mutable GDN states and the one KV slot touched by this step.

    In particular, never restore an entire KV pool: other requests can own other
    physical blocks. Use index_copy_ into original storage, not advanced-index
    assignment to a temporary tensor.
    """

    @torch.inference_mode()
    def __init__(self, kv_cache, gdn_states, seq_id: int, slot_mapping: torch.Tensor):
        if slot_mapping.shape != (1,) or slot_mapping.dtype != torch.long:
            raise ValueError("Expected a single physical KV slot in int64 slot_mapping")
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
        self.saved_flags = {
            layer: state.initialized
            for layer, state in gdn_states._views[seq_id].items()
        }
        self.pointers = (
            kv_cache.k_cache.data_ptr(), kv_cache.v_cache.data_ptr(),
            gdn_states.conv.data_ptr(), gdn_states.recurrent.data_ptr(),
        )

    @torch.inference_mode()
    def restore(self) -> None:
        if self.gdn_states.seq_to_slot.get(self.seq_id) != self.gdn_slot:
            raise RuntimeError("GDN slot changed during capture preparation")
        actual = (
            self.kv_cache.k_cache.data_ptr(), self.kv_cache.v_cache.data_ptr(),
            self.gdn_states.conv.data_ptr(), self.gdn_states.recurrent.data_ptr(),
        )
        if actual != self.pointers:
            raise RuntimeError("A persistent state pool was reallocated")
        self.flat_k.index_copy_(1, self.kv_slot, self.saved_k)
        self.flat_v.index_copy_(1, self.kv_slot, self.saved_v)
        self.conv.copy_(self.saved_conv)
        self.recurrent.copy_(self.saved_recurrent)
        for layer, flag in self.saved_flags.items():
            self.gdn_states._views[self.seq_id][layer].initialized = flag


class DecodeGraphSession:
    """Capture one model forward; replay returns logits in a reused GPU buffer."""

    def __init__(self, model: Qwen35ForCausalLM, kv_cache, gdn_states, request_id: int, *,
                 max_blocks: int, device="cuda", warmup_steps: int = 3):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DecodeGraphSession requires CUDA")
        if warmup_steps < 1:
            raise ValueError("Graph warmup_steps must be positive")
        self.request_id = request_id
        self.model = model
        self.kv_cache = kv_cache
        self.gdn_states = gdn_states
        self.gdn_slot = gdn_states.seq_to_slot[request_id]
        self.static_inputs = StaticDecodeInputs(request_id, max_blocks, device=device)
        self.warmup_steps = warmup_steps
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self.static_next_tokens: torch.Tensor | None = None
        self.feedback_ready = False
        self.owner_stream_id: int | None = None
        self.capture_stream = None
        self.closed = False

    def _check_live(self) -> None:
        if self.closed or self.gdn_states.seq_to_slot.get(self.request_id) != self.gdn_slot:
            raise RuntimeError("Graph Session is closed or its GDN request slot changed")
        if self.owner_stream_id is not None:
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != self.owner_stream_id:
                raise RuntimeError("Graph Replay must run on the captured owner stream")

    def _run_model_with_static_inputs(self) -> torch.Tensor:
        """Call Qwen35ForCausalLM's whole-model entry, from token IDs to logits."""
        return self.model.forward_decode_token(
            input_ids=self.static_inputs.input_ids,
            positions=self.static_inputs.positions,
            metadata=self.static_inputs.metadata,
            kv_cache=self.kv_cache,
            gdn_states=self.gdn_states,
            request_id=self.request_id,
        )

    @torch.inference_mode()
    def capture(self, first_decode_batch) -> None:
        self._check_live()
        if self.graph is not None:
            raise RuntimeError("This request's graph has already been captured")
        if not all(state.initialized for state in
                   self.gdn_states._views[self.request_id].values()):
            raise RuntimeError("Prefill must initialize every GDN layer before capture")
        self.static_inputs.load(first_decode_batch)
        owner = torch.cuda.current_stream(self.device)
        # Snapshot and input copy are scheduled on owner. The side stream waits.
        saved = DecodeStateSnapshot(
            self.kv_cache, self.gdn_states, self.request_id,
            self.static_inputs.slot_mapping,
        )
        side = torch.cuda.Stream(device=self.device)
        try:
            side.wait_stream(owner)
            with torch.cuda.stream(side):
                for _ in range(self.warmup_steps):
                    self._run_model_with_static_inputs()
            owner.wait_stream(side)
            saved.restore()
            owner.synchronize()

            # Ensure capture sees restored input/state, not warmup mutations.
            side.wait_stream(owner)
            graph = torch.cuda.CUDAGraph()
            # Capture Embedding, every Decoder layer, final Norm, and LM Head.
            # Scheduling and sampling remain with the caller outside this region.
            with torch.cuda.graph(graph, stream=side):
                output = self._run_model_with_static_inputs()
                next_tokens = output.argmax(dim=-1)
                self.static_inputs.input_ids.copy_(next_tokens)
            owner.wait_stream(side)
            owner.synchronize()
            # Defensive restore (GPU kernels captured rather than replayed).
            saved.restore()
            owner.synchronize()

            self.graph = graph
            self.static_logits = output
            self.static_next_tokens = next_tokens
            self.feedback_ready = False
            self.capture_stream = side
            self.owner_stream_id = owner.cuda_stream
        except BaseException:
            # Best-effort restoration. Preserve the first capture error; a failed
            # CUDA capture can leave the stream in an error state.
            try:
                owner.wait_stream(side)
                owner.synchronize()
                saved.restore()
                owner.synchronize()
            except Exception:
                pass
            raise

    def invalidate_feedback(self) -> None:
        """Force the next replay to reload the CPU-authoritative token."""
        self.feedback_ready = False

    @torch.inference_mode()
    def replay(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_live()
        if self.graph is None or self.static_logits is None or self.static_next_tokens is None:
            raise RuntimeError("Graph capture must succeed before replay")
        self.static_inputs.load(batch, copy_input_ids=not self.feedback_ready)
        self.graph.replay()
        self.feedback_ready = True
        return self.static_logits, self.static_next_tokens

    def close(self) -> None:
        if not self.closed:
            if self.graph is not None:
                torch.cuda.synchronize(self.device)
            self.closed = True
            self.graph = None
            self.static_logits = None
            self.static_next_tokens = None
            self.feedback_ready = False
            self.capture_stream = None
