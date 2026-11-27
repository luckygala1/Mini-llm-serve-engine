"""Builds Eager query batches and executes a decoder-only model."""
import torch
from .prepared_batch import PreparedBatch
from mini_llm.attention.metadata import AttentionMetadata


class ModelRunner:
    def __init__(self, model, kv_cache_manager, device="cuda"):
        self.model = model.to(device).eval()
        self.device = device
        self.kv_cache = kv_cache_manager

    def can_use_decode_graph(self, scheduler_output, seq_map, sampling_params=None) -> bool:
        """The base runner only supports Eager execution."""
        return False

    def prepare_eager(self, scheduler_output, seq_map, sampling_params=None) -> PreparedBatch:
        input_ids, positions, query_start_loc = [], [], [0]
        seq_ids, seq_lens, context_lens, is_prefill = [], [], [], []
        slot_mapping, logits_indices, sample_seq_ids, seqs = [], [], [], []
        for seq_id, n in scheduler_output.num_scheduled_tokens.items():
            seq = seq_map[seq_id]
            start, end = seq.num_computed_tokens, seq.num_computed_tokens + n
            self.kv_cache.block_manager.ensure_capacity(seq, end)
            seqs.append(seq)
            seq_ids.append(seq_id)
            input_ids.extend(seq.token_ids[start:end])
            positions.extend(range(start, end))
            context_lens.append(start)
            seq_lens.append(end)
            is_prefill.append(start < seq.num_prompt_tokens)
            slot_mapping.extend(self.kv_cache.build_slot_mapping(seq, start, end))
            query_start_loc.append(query_start_loc[-1] + n)
            if end == seq.num_tokens:
                logits_indices.append(query_start_loc[-1] - 1)  # flattened index
                sample_seq_ids.append(seq_id)
        t = lambda xs, dtype: torch.tensor(xs, device=self.device, dtype=dtype)
        input_ids_t = t(input_ids, torch.long)
        positions_t = t(positions, torch.long)
        metadata = AttentionMetadata(
            seq_ids=seq_ids,
            query_start_loc=t(query_start_loc, torch.int32),
            seq_lens=t(seq_lens, torch.int32),
            context_lens=t(context_lens, torch.int32),
            block_table=self.kv_cache.build_block_table(seqs),
            slot_mapping=t(slot_mapping, torch.long),
            positions=positions_t,
            is_prefill=is_prefill,
        )
        return PreparedBatch(input_ids_t, positions_t, metadata,
                             t(logits_indices, torch.long), sample_seq_ids)

    @torch.inference_mode()
    def execute_eager(self, batch: PreparedBatch, sampling_params=None) -> torch.Tensor:
        return self.model(input_ids=batch.input_ids, positions=batch.positions,
                          attention_metadata=batch.attention_metadata, kv_cache=self.kv_cache)

    def execute_eager_for_sampling(self, batch: PreparedBatch, sampling_params):
        logits = self.execute_eager(batch, sampling_params)
        return logits.index_select(0, batch.logits_indices)

    def free_sequence(self, seq) -> None:
        self.kv_cache.free_sequence(seq)
