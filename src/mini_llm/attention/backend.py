from abc import ABC, abstractmethod
import torch
from .metadata import AttentionMetadata


class AttentionBackend(ABC):
    @abstractmethod
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                layer_idx: int, metadata: AttentionMetadata, kv_cache) -> torch.Tensor:
        raise NotImplementedError
