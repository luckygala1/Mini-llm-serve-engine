"""Opt-in Runner; the original Qwen2.5 Runner remains unchanged."""
import torch
from .model_runner import ModelRunner


class HybridModelRunner(ModelRunner):
    def __init__(self, model, kv_cache_manager, gdn_states, device="cuda"):
        if kv_cache_manager.block_manager.enable_prefix_cache:
            raise ValueError("Hybrid prefix reuse requires GDN snapshots; disable it in v1")
        super().__init__(model, kv_cache_manager, device)
        self.gdn_states = gdn_states
        self._pending = None
        self._poisoned = False
        self.check_finite = False

    def prepare_inputs(self, scheduler_output, seq_map):
        if self._poisoned or self._pending is not None:
            raise RuntimeError("Runner is failed or has an unexecuted batch; rebuild/abort explicitly")
        manager = self.kv_cache.block_manager
        required, new_ids = 0, []
        plan = {}
        for seq_id, n in scheduler_output.num_scheduled_tokens.items():
            seq = seq_map[seq_id]
            start, end = seq.num_computed_tokens, seq.num_computed_tokens + n
            if n <= 0 or end > seq.num_tokens or seq.num_cached_tokens:
                raise ValueError("Invalid/skipped-prefix hybrid batch")
            if end > self.model.config.max_position_embeddings:
                raise ValueError("Request exceeds model position capacity")
            required += max(0, (end + manager.block_size - 1) // manager.block_size - len(seq.block_table))
            if seq_id not in self.gdn_states.seq_to_slot:
                if start:
                    raise RuntimeError("New GDN request cannot start after a skipped prefix")
                new_ids.append(seq_id)
            elif self.gdn_states.processed_tokens[seq_id] != start:
                raise RuntimeError("GDN and Scheduler histories differ")
            plan[seq_id] = (start, n)
        if required > len(manager.free_block_ids) or len(new_ids) > len(self.gdn_states.free_slots):
            raise RuntimeError("Insufficient KV/GDN capacity; preemption is not implemented")
        for seq_id, (start, _) in plan.items():
            self.gdn_states.acquire(seq_id, start)
        try:
            batch = super().prepare_inputs(scheduler_output, seq_map)
        except Exception:
            self._poisoned = True
            raise
        self._pending = (batch, plan)
        return batch

    @torch.inference_mode()
    def execute(self, batch):
        if self._poisoned or self._pending is None or self._pending[0] is not batch:
            raise RuntimeError("execute must consume this Runner's prepared batch exactly once")
        try:
            logits = self.model(input_ids=batch.input_ids, positions=batch.positions,
                                attention_metadata=batch.attention_metadata, kv_cache=self.kv_cache,
                                gdn_states=self.gdn_states)
            if self.check_finite and not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Nonfinite model logits")
            for seq_id, (start, count) in self._pending[1].items():
                self.gdn_states.commit(seq_id, start, count)
        except Exception:
            # A partially executed model may already have modified per-layer states.
            self._poisoned = True
            raise
        self._pending = None
        return logits

    def free_sequence(self, seq):
        if seq.seq_id not in self.gdn_states.seq_to_slot:
            raise RuntimeError("Missing GDN request during resource release")
        self.kv_cache.free_sequence(seq)
        self.gdn_states.release(seq.seq_id)
