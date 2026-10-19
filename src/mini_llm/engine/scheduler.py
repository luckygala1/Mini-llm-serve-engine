from dataclasses import dataclass, field
from collections import deque
from .sequence import Sequence, SequenceStatus
from .block_manager import BlockManager


@dataclass
class SchedulerOutput:
    num_scheduled_tokens: dict[int, int] = field(default_factory=dict)

    @property
    def total_num_scheduled_tokens(self) -> int:
        return sum(self.num_scheduled_tokens.values())


class Scheduler:
    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int,
                 block_manager: BlockManager | None = None):
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add_sequence(self, seq: Sequence) -> None:
        if not seq.prompt_token_ids:
            raise ValueError("prompt_token_ids cannot be empty")
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput:
        self.running = [seq for seq in self.running if not seq.is_finished]
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting.popleft()
            if self.block_manager is not None:
                computed = self.block_manager.find_cached_prefix(seq)
                seq.num_computed_tokens = computed
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
        budget = self.max_num_batched_tokens
        output = SchedulerOutput()
        for seq in self.running:
            remaining = seq.num_uncomputed_tokens
            if remaining <= 0:
                continue
            n = min(remaining, budget)
            if n == 0:
                break
            output.num_scheduled_tokens[seq.seq_id] = n
            budget -= n
            if budget == 0:
                break
        return output

    def mark_computed(self, output: SchedulerOutput) -> None:
        seq_map = {seq.seq_id: seq for seq in self.running}
        for seq_id, n in output.num_scheduled_tokens.items():
            seq = seq_map[seq_id]
            seq.num_computed_tokens += n
            if self.block_manager is not None:
                self.block_manager.seal_full_blocks(seq, seq.num_computed_tokens)

    scheduler = schedule  # compatibility with older calls


scheduleroutput = SchedulerOutput
scheduler = Scheduler
