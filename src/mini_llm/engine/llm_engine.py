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
        graph_readback_pending = False
        take_graph_tokens = getattr(self.model_runner, "take_graph_sampled_tokens", None)
        graph_tokens = take_graph_tokens() if callable(take_graph_tokens) else None
        if graph_tokens is not None:
            if graph_tokens.shape != (len(batch.sample_seq_ids),):
                raise RuntimeError("Graph sampled-token count does not match batch requests")
            enqueue_readback = getattr(self.model_runner, "enqueue_graph_token_readback", None)
            if not callable(enqueue_readback):
                raise RuntimeError("Graph runner must provide asynchronous token readback")
            enqueue_readback(graph_tokens)
            graph_readback_pending = True
        elif hasattr(batch, "logits_indices") and batch.logits_indices.numel():
            sample_logits = logits.index_select(0, batch.logits_indices)
            next_tokens = self.sampler.sample(sample_logits, sampling_params)
        elif batch.sample_seq_ids:
            raise RuntimeError("Graph batch did not return its sampled token")
        # CPU-only scheduler bookkeeping can overlap the in-flight D2H copy.
        self.scheduler.mark_computed(scheduled)
        if graph_readback_pending:
            token_ids = self.model_runner.wait_graph_token_readback()
        else:
            token_ids = next_tokens.tolist() if next_tokens is not None else []
        sampled_tokens = {}
        if token_ids:
            for seq_id, token_id in zip(batch.sample_seq_ids, token_ids):
                seq = seq_map[seq_id]
                seq.append_token(int(token_id))
                sampled_tokens[seq_id] = int(token_id)
                if seq.is_finished:
                    self.model_runner.free_sequence(seq)
        return {"sampled_tokens": sampled_tokens}


LLMengine = LLMEngine
