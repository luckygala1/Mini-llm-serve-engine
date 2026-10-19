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
