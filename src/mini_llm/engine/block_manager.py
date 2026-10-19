"""Physical KV block allocation and whole-block prefix caching.

This is a single-process educational manager, not the preemptive vLLM V1 allocator.
"""
from collections import deque
from dataclasses import dataclass, field
import hashlib
from .sequence import Sequence


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    token_ids: list[int] = field(default_factory=list)
    block_hash: int | None = None


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_cache: bool = False):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.hash_to_block_id: dict[int, int] = {}

    @staticmethod
    def _hash_block(token_ids: list[int], prefix_hash: int | None) -> int:
        h = hashlib.blake2b(digest_size=8)
        if prefix_hash is not None:
            h.update(prefix_hash.to_bytes(8, "little", signed=False))
        for token_id in token_ids:
            h.update(int(token_id).to_bytes(8, "little", signed=True))
        return int.from_bytes(h.digest(), "little", signed=False)

    def _take_free_block(self) -> Block:
        if not self.free_block_ids:
            raise RuntimeError("KV cache exhausted (preemption not implemented)")
        block = self.blocks[self.free_block_ids.popleft()]
        if block.ref_count != 0:
            raise AssertionError("free list contains an in-use block")
        if block.block_hash is not None and self.hash_to_block_id.get(block.block_hash) == block.block_id:
            del self.hash_to_block_id[block.block_hash]
        block.ref_count = 1
        block.block_hash = None
        block.token_ids.clear()
        self.used_block_ids.add(block.block_id)
        return block

    def _acquire_existing(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        block.ref_count += 1

    def _release_block(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count <= 0:
            raise AssertionError("double free")
        block.ref_count -= 1
        if block.ref_count == 0:
            self.used_block_ids.discard(block_id)
            self.free_block_ids.append(block_id)

    def ensure_capacity(self, seq: Sequence, num_tokens: int) -> None:
        target_blocks = (num_tokens + self.block_size - 1) // self.block_size
        required = target_blocks - len(seq.block_table)
        if required > len(self.free_block_ids):
            raise RuntimeError("KV cache exhausted: insufficient free physical blocks")
        for _ in range(max(required, 0)):
            seq.block_table.append(self._take_free_block().block_id)

    def find_cached_prefix(self, seq: Sequence) -> int:
        if not self.enable_prefix_cache:
            return 0
        if seq.block_table:
            raise RuntimeError("prefix lookup requires an unallocated sequence")
        # Never skip all prompt tokens: last computed logits are needed for sampling.
        max_blocks = max(seq.num_prompt_tokens - 1, 0) // self.block_size
        parent_hash: int | None = None
        matched: list[int] = []
        for idx in range(max_blocks):
            tokens = seq.block(idx, self.block_size)
            if len(tokens) != self.block_size:
                break
            block_hash = self._hash_block(tokens, parent_hash)
            block_id = self.hash_to_block_id.get(block_hash)
            if block_id is None or self.blocks[block_id].token_ids != tokens:
                break
            matched.append(block_id)
            parent_hash = block_hash
        for block_id in matched:
            self._acquire_existing(block_id)
        seq.block_table.extend(matched)
        seq.num_cached_tokens = len(matched) * self.block_size
        return seq.num_cached_tokens

    def seal_full_blocks(self, seq: Sequence, num_computed_tokens: int | None = None) -> None:
        if not self.enable_prefix_cache:
            return
        computed = seq.num_computed_tokens if num_computed_tokens is None else num_computed_tokens
        parent_hash = None
        for idx in range(computed // self.block_size):
            block_id = seq.block_table[idx]
            tokens = seq.block(idx, self.block_size)
            if len(tokens) != self.block_size:
                break
            block_hash = self._hash_block(tokens, parent_hash)
            block = self.blocks[block_id]
            # Keep the existing index on duplicate content; never point to uncomputed KV.
            existing = self.hash_to_block_id.get(block_hash)
            if existing is None:
                self.hash_to_block_id[block_hash] = block_id
            block.block_hash = block_hash
            block.token_ids = list(tokens)
            parent_hash = block_hash

    def free(self, seq: Sequence) -> None:
        for block_id in reversed(seq.block_table):
            self._release_block(block_id)
        seq.block_table.clear()
        seq.num_cached_tokens = 0


Block_manager = BlockManager  # compatibility with older notebooks
