"""Explicit Graph/Eager execution, followed by CPU output and stop handling."""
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
        return self._execute_scheduled_step(scheduled, sampling_params)

    def _execute_scheduled_step(self, scheduled, sampling_params):
        """Execute an existing schedule once; used by the window fallback too."""
        if scheduled.total_num_scheduled_tokens == 0:
            return {"sampled_tokens": {}}
        seq_map = {seq.seq_id: seq for seq in self.scheduler.running}
        runner = self.model_runner

        if runner.can_use_decode_graph(scheduled, seq_map, sampling_params):
            # Graph includes the full model and greedy sampling.
            batch = runner.prepare_graph_decode(scheduled, seq_map, sampling_params)
            logits, next_tokens = runner.execute_graph_decode(batch, sampling_params)
            if next_tokens.shape != (len(batch.sample_seq_ids),):
                raise RuntimeError("Graph sampled-token count does not match batch requests")
            runner.enqueue_graph_token_readback(next_tokens)
            # CPU bookkeeping can overlap queued GPU work; collection waits below.
            self.scheduler.mark_computed(scheduled)
            token_ids = runner.wait_graph_token_readback()
        else:
            # Eager returns logits; the engine samples only completed query tails.
            batch = runner.prepare_eager(scheduled, seq_map, sampling_params)
            logits = runner.execute_eager(batch, sampling_params)
            next_tokens = None
            if batch.logits_indices.numel():
                sample_logits = logits.index_select(0, batch.logits_indices)
                next_tokens = self.sampler.sample(sample_logits, sampling_params)
            elif batch.sample_seq_ids:
                raise RuntimeError("Eager sampling requires logits indices")
            self.scheduler.mark_computed(scheduled)
            token_ids = next_tokens.tolist() if next_tokens is not None else []

        sampled_tokens = {}
        if token_ids:
            for seq_id, token_id in zip(batch.sample_seq_ids, token_ids):
                seq = seq_map[seq_id]
                seq.append_token(int(token_id))
                sampled_tokens[seq_id] = int(token_id)
                if seq.is_finished:
                    runner.free_sequence(seq)
        return {"sampled_tokens": sampled_tokens}


LLMengine = LLMEngine
