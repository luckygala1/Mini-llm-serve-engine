from dataclasses import dataclass
import torch
from .block_manager import BlockManager
from .sequence import Sequence


@dataclass
class KVCacheConfig:
    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    device: str


class KVCacheManager:
    def __init__(self, config: KVCacheConfig, block_manager: BlockManager):
        if (config.num_blocks, config.block_size) != (block_manager.num_blocks, block_manager.block_size):
            raise ValueError("KV config and BlockManager physical layout mismatch")
        self.config = config
        self.block_manager = block_manager
        shape = (config.num_layers, config.num_blocks, config.block_size,
                 config.num_kv_heads, config.head_dim)
        self.k_cache = torch.empty(shape, dtype=config.dtype, device=config.device)
        self.v_cache = torch.empty(shape, dtype=config.dtype, device=config.device)

    def get_layer_cache(self, layer_idx: int):
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def build_slot_mapping(self, seq: Sequence, start: int, end: int) -> list[int]:
        block_size = self.config.block_size
        return [seq.block_table[pos // block_size] * block_size + pos % block_size
                for pos in range(start, end)]

    def build_block_table(self, seqs: list[Sequence]) -> torch.Tensor:
        max_blocks = max((len(seq.block_table) for seq in seqs), default=0)
        table = torch.full((len(seqs), max_blocks), -1, dtype=torch.int32, device=self.config.device)
        for idx, seq in enumerate(seqs):
            if seq.block_table:
                table[idx, :len(seq.block_table)] = torch.tensor(
                    seq.block_table, dtype=torch.int32, device=self.config.device)
        return table

    def write(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
              slot_mapping: torch.Tensor) -> None:
        k_cache, v_cache = self.get_layer_cache(layer_idx)
        slot_mapping = slot_mapping.to(device=k_cache.device, dtype=torch.long)
        shape = (-1, self.config.num_kv_heads, self.config.head_dim)
        k_cache.view(*shape).index_copy_(0, slot_mapping, key)
        v_cache.view(*shape).index_copy_(0, slot_mapping, value)

    def free_sequence(self, seq: Sequence) -> None:
        self.block_manager.free(seq)


KVcache_config = KVCacheConfig
KVcache_manager = KVCacheManager
