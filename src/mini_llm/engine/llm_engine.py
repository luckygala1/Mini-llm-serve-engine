"""Orchestration: schedule -> prepare -> forward -> sample -> commit."""
from .scheduler import Scheduler
from .model_runner import ModelRunner


class LLMEngine:
    def __init__(self, scheduler: Scheduler, model_runner: ModelRunner, sampler):
        self.scheduler = scheduler
        self.model_runner = model_runner
        self.sampler = sampler
        if scheduler.block_manager is not None and scheduler.block_manager is not model_runner.kv_cache.block_manager:
            raise ValueError("Scheduler and ModelRunner must share the same BlockManager")

    def add_request(self, seq):
        self.scheduler.add_sequence(seq)

    def step(self, sampling_params):
        scheduled = self.scheduler.schedule()
        if scheduled.total_num_scheduled_tokens == 0:
            return {"sampled_tokens": {}}
        seq_map = {seq.seq_id: seq for seq in self.scheduler.running}
        batch = self.model_runner.prepare_inputs(
            scheduled, seq_map, sampling_params=sampling_params
        )
        logits = self.model_runner.execute(batch, sampling_params=sampling_params)
        next_tokens = None
        take_graph_tokens = getattr(self.model_runner, "take_graph_sampled_tokens", None)
        graph_tokens = take_graph_tokens() if callable(take_graph_tokens) else None
        if graph_tokens is not None:
            if graph_tokens.shape != (len(batch.sample_seq_ids),):
                raise RuntimeError("Graph sampled-token count does not match batch requests")
            next_tokens = graph_tokens
        elif hasattr(batch, "logits_indices") and batch.logits_indices.numel():
            sample_logits = logits.index_select(0, batch.logits_indices)
            next_tokens = self.sampler.sample(sample_logits, sampling_params)
        elif batch.sample_seq_ids:
            raise RuntimeError("Graph batch did not return its sampled token")
        self.scheduler.mark_computed(scheduled)
        sampled_tokens = {}
        if next_tokens is not None:
            for seq_id, token_id in zip(batch.sample_seq_ids, next_tokens.tolist()):
                seq = seq_map[seq_id]
                seq.append_token(int(token_id))
                sampled_tokens[seq_id] = int(token_id)
                if seq.is_finished:
                    self.model_runner.free_sequence(seq)
        return {"sampled_tokens": sampled_tokens}


LLMengine = LLMEngine
