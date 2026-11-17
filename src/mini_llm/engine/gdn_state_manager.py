"""Request-to-slot mapping for fixed-address GDN states (single-stream Eager v1)."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import torch


@dataclass
class GDNLayerState:
    conv: torch.Tensor
    recurrent: torch.Tensor
    initialized: bool = False


class GDNStateManager:
    def __init__(self, config, max_num_seqs: int, *, device, dtype):
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        self.layer_to_slot = {layer: i for i, layer in enumerate(config.gdn_layers)}
        self.capacity = max_num_seqs
        self.conv = torch.zeros(
            max_num_seqs, len(config.gdn_layers), config.conv_dim, config.linear_conv_kernel_dim,
            device=device, dtype=dtype)
        self.recurrent = torch.zeros(
            max_num_seqs, len(config.gdn_layers), config.linear_num_value_heads,
            config.linear_key_head_dim, config.linear_value_head_dim,
            device=device, dtype=torch.float32)
        self.free_slots = deque(range(max_num_seqs))
        self.seq_to_slot: dict[int, int] = {}
        self.processed_tokens: dict[int, int] = {}
        self._views: dict[int, dict[int, GDNLayerState]] = {}

    def acquire(self, seq_id: int, start: int = 0) -> int:
        if seq_id in self.seq_to_slot:
            if self.processed_tokens[seq_id] != start:
                raise RuntimeError("Scheduler and GDN history disagree; do not skip/replay a prefix")
            return self.seq_to_slot[seq_id]
        if start != 0:
            raise RuntimeError("Cannot create GDN history after a skipped prefix")
        if not self.free_slots:
            raise RuntimeError("No free GDN request slot")
        slot = self.free_slots.popleft()
        self.conv[slot].zero_()
        self.recurrent[slot].zero_()
        self.seq_to_slot[seq_id] = slot
        self.processed_tokens[seq_id] = 0
        self._views[seq_id] = {
            layer: GDNLayerState(self.conv[slot, i].unsqueeze(0),
                                 self.recurrent[slot, i].unsqueeze(0))
            for layer, i in self.layer_to_slot.items()
        }
        return slot

    def get(self, seq_id: int, layer_idx: int) -> GDNLayerState:
        return self._views[seq_id][layer_idx]

    def commit(self, seq_id: int, start: int, count: int) -> None:
        if count <= 0 or self.processed_tokens[seq_id] != start:
            raise RuntimeError("Noncontiguous GDN progress")
        # This is a consistency mirror, not a second position generator.
        self.processed_tokens[seq_id] = start + count

    def release(self, seq_id: int) -> None:
        if seq_id not in self.seq_to_slot:
            raise KeyError(f"Unknown GDN request {seq_id}")
        slot = self.seq_to_slot.pop(seq_id)
        del self._views[seq_id], self.processed_tokens[seq_id]
        # Reused requests must never observe earlier requests' recurrent history.
        self.conv[slot].zero_()
        self.recurrent[slot].zero_()
        self.free_slots.append(slot)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.conv, self.recurrent))
