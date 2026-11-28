"""Fixed-address GPU inputs for one-request Decode Graph execution."""
from __future__ import annotations

import torch
from mini_llm.attention.metadata import AttentionMetadata
from .prepared_batch import PreparedBatch, GraphDecodeBatch


class StaticDecodeInputs:
    def __init__(self, seq_id: int, max_blocks: int, device="cuda"):
        if max_blocks <= 0:
            raise ValueError("max_blocks must be positive")
        self.seq_id = seq_id
        self.device = torch.device(device)
        self.input_ids = torch.empty(1, dtype=torch.long, device=self.device)
        self.positions = torch.empty(1, dtype=torch.long, device=self.device)
        self.slot_mapping = torch.empty(1, dtype=torch.long, device=self.device)
        self.seq_lens = torch.empty(1, dtype=torch.int32, device=self.device)
        self.context_lens = torch.empty(1, dtype=torch.int32, device=self.device)
        self.block_table = torch.full((1, max_blocks), -1, dtype=torch.int32, device=self.device)
        self.host_block_table = torch.full(
            (1, max_blocks), -1, dtype=torch.int32, device="cpu",
            pin_memory=self.device.type == "cuda",
        )
        self._uploaded_block_ids: tuple[int, ...] | None = None
        self._block_table_copy_done = (torch.cuda.Event() if self.device.type == "cuda" else None)
        self._block_table_copy_started = False
        self.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        self.metadata = AttentionMetadata(
            seq_ids=[seq_id], query_start_loc=self.query_start_loc,
            seq_lens=self.seq_lens, context_lens=self.context_lens,
            block_table=self.block_table, slot_mapping=self.slot_mapping,
            positions=self.positions, is_prefill=[False],
        )

    def rebind(self, seq_id: int) -> None:
        """Invalidate CPU metadata for the next initial-state upload."""
        self.seq_id = seq_id
        self.metadata.seq_ids[:] = [seq_id]
        self._uploaded_block_ids = None

    def _copy_block_table(self, block_ids: tuple[int, ...]) -> None:
        if not block_ids or len(block_ids) > self.block_table.shape[1]:
            raise RuntimeError("Graph Block Table is empty or exceeds the captured bucket")
        if any(block_id < 0 for block_id in block_ids):
            raise ValueError("Physical Block IDs must be non-negative")
        if block_ids == self._uploaded_block_ids:
            return
        # A CUDA copy may still be reading this pinned CPU allocation even when
        # copy_ has returned. Window collection normally makes this query ready.
        # Reject premature reuse instead of hiding a new blocking wait here.
        if (self._block_table_copy_started and self._block_table_copy_done is not None
                and not self._block_table_copy_done.query()):
            raise RuntimeError("Previous Block Table H2D is pending; collect the preceding window first")
        self.host_block_table.fill_(-1)
        for index, block_id in enumerate(block_ids):
            self.host_block_table[0, index] = block_id
        self.block_table.copy_(self.host_block_table, non_blocking=self.device.type == "cuda")
        if self._block_table_copy_done is not None:
            self._block_table_copy_done.record(torch.cuda.current_stream(self.device))
            self._block_table_copy_started = True
        self._uploaded_block_ids = tuple(block_ids)

    @torch.inference_mode()
    def load_graph_batch(
        self, batch: GraphDecodeBatch, *, initialize_state: bool, block_size: int
    ) -> None:
        if batch.seq_id != self.seq_id or batch.sample_seq_ids != (self.seq_id,):
            raise ValueError("Graph batch belongs to a different request")
        if block_size <= 0 or batch.position < 0:
            raise ValueError("Invalid Graph position or Block Size")
        if batch.seq_len != batch.position + 1 or batch.context_len != batch.position:
            raise ValueError("Graph Decode lengths do not match the current token position")
        logical_block = batch.position // block_size
        if logical_block >= len(batch.block_table):
            raise RuntimeError("CPU BlockManager did not allocate the current logical KV block")
        expected_slot = batch.block_table[logical_block] * block_size + batch.position % block_size
        if batch.initial_slot != expected_slot:
            raise ValueError("Graph batch initial_slot does not match its Block Table")
        if initialize_state:
            self.input_ids.fill_(batch.input_token_id)
            self.positions.fill_(batch.position)
            self.seq_lens.fill_(batch.seq_len)
            self.context_lens.fill_(batch.context_len)
            self.slot_mapping.fill_(batch.initial_slot)
        self._copy_block_table(batch.block_table)

    @torch.inference_mode()
    def load(self, batch: PreparedBatch, *, copy_input_ids: bool = True) -> None:
        src = batch.attention_metadata
        if (batch.input_ids.shape != (1,) or batch.positions.shape != (1,) or
                src.slot_mapping.shape != (1,) or src.seq_lens.shape != (1,) or
                src.context_lens.shape != (1,) or src.block_table.ndim != 2 or
                src.block_table.shape[0] != 1 or
                src.seq_ids != [self.seq_id] or src.is_prefill != [False]):
            raise ValueError("Expected one decode token for the configured request")
        n = src.block_table.shape[1]
        if n > self.block_table.shape[1]:
            raise RuntimeError("Requested KV table exceeds the captured context bucket")
        if copy_input_ids:
            self.input_ids.copy_(batch.input_ids)
        self.positions.copy_(batch.positions)
        self.slot_mapping.copy_(src.slot_mapping)
        self.seq_lens.copy_(src.seq_lens)
        self.context_lens.copy_(src.context_lens)
        self.block_table.fill_(-1)
        self.block_table[:, :n].copy_(src.block_table)
        # This path can change the GPU table independently of pinned staging.
        self._uploaded_block_ids = None
