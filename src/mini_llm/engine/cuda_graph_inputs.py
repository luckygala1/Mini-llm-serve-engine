"""Stable single-request decode metadata buffers (not a Graph capture runner).

Copied from the hands-on static-input design: the tensor storages are allocated
once. load() only updates contents and checks the fixed context bucket.
"""
from __future__ import annotations

import torch
from mini_llm.attention.metadata import AttentionMetadata
from .prepared_batch import PreparedBatch


class StaticDecodeInputs:
    def __init__(self, seq_id: int, max_blocks: int, device="cuda"):
        if max_blocks <= 0:
            raise ValueError("max_blocks must be positive")
        self.seq_id = seq_id
        self.input_ids = torch.empty(1, dtype=torch.long, device=device)
        self.positions = torch.empty(1, dtype=torch.long, device=device)
        self.slot_mapping = torch.empty(1, dtype=torch.long, device=device)
        self.seq_lens = torch.empty(1, dtype=torch.int32, device=device)
        self.context_lens = torch.empty(1, dtype=torch.int32, device=device)
        self.block_table = torch.full((1, max_blocks), -1, dtype=torch.int32, device=device)
        self.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
        self.metadata = AttentionMetadata(
            seq_ids=[seq_id], query_start_loc=self.query_start_loc,
            seq_lens=self.seq_lens, context_lens=self.context_lens,
            block_table=self.block_table, slot_mapping=self.slot_mapping,
            positions=self.positions, is_prefill=[False],
        )
        self.batch = PreparedBatch(
            input_ids=self.input_ids, positions=self.positions,
            attention_metadata=self.metadata,
            logits_indices=torch.tensor([0], dtype=torch.long, device=device),
            sample_seq_ids=[seq_id],
        )

    def load(self, batch: PreparedBatch) -> PreparedBatch:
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
        self.input_ids.copy_(batch.input_ids)
        self.positions.copy_(batch.positions)
        self.slot_mapping.copy_(src.slot_mapping)
        self.seq_lens.copy_(src.seq_lens)
        self.context_lens.copy_(src.context_lens)
        self.block_table.fill_(-1)
        self.block_table[:, :n].copy_(src.block_table)
        return self.batch
