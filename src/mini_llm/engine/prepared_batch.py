from dataclasses import dataclass
import torch
from mini_llm.attention.metadata import AttentionMetadata


@dataclass
class PreparedBatch:
    input_ids: torch.Tensor
    positions: torch.Tensor
    attention_metadata: AttentionMetadata
    logits_indices: torch.Tensor
    sample_seq_ids: list[int]


Prepared_batch = PreparedBatch


@dataclass(frozen=True)
class GraphDecodeBatch:
    """CPU-only scheduling data for one single-token Graph Decode step."""
    seq_id: int
    input_token_id: int
    position: int
    seq_len: int
    context_len: int
    initial_slot: int
    block_table: tuple[int, ...]
    sample_seq_ids: tuple[int, ...]


@dataclass(frozen=True)
class GraphDecodeWindow:
    """One CPU reservation for consecutive autoregressive Graph replays.

    Only first_batch.input_token_id is known to Python at submission time.
    Later inputs come from device-side token feedback, not a prefetched batch.
    """
    first_batch: GraphDecodeBatch
    num_steps: int
