from dataclasses import dataclass, field
from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class Sequence:
    seq_id: int
    prompt: str
    prompt_token_ids: list[int]
    max_new_tokens: int = 128
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    num_computed_tokens: int = 0
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    stop_token_ids: tuple[int, ...] = ()
    finish_reason: str | None = None

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)

    @property
    def token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_uncomputed_tokens(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    @property
    def num_uncomputed(self) -> int:
        return self.num_uncomputed_tokens

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def num_blocks(self, block_size: int) -> int:
        return (self.num_tokens + block_size - 1) // block_size

    def block(self, block_idx: int, block_size: int) -> list[int]:
        start = block_idx * block_size
        return self.token_ids[start:start + block_size]

    def get_token_ids(self, start: int, end: int) -> list[int]:
        return self.token_ids[start:end]

    def append_token(self, token_id: int) -> None:
        if self.is_finished:
            raise RuntimeError("Cannot append to a finished sequence")
        self.output_token_ids.append(int(token_id))
        if token_id in self.stop_token_ids:
            self.status = SequenceStatus.FINISHED
            self.finish_reason = "stop"
        elif len(self.output_token_ids) >= self.max_new_tokens:
            self.status = SequenceStatus.FINISHED
            self.finish_reason = "length"
