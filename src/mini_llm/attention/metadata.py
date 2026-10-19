from dataclasses import dataclass
import torch


@dataclass
class AttentionMetadata:
    seq_ids: list[int]
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    positions: torch.Tensor
    is_prefill: list[bool]


Attention_medadate = AttentionMetadata  # backwards compatibility
