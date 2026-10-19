"""Slow, exact reference backend for paged causal attention (MHA/GQA/MQA)."""
import math
import torch
from .backend import AttentionBackend


class NaivePagedAttentionBackend(AttentionBackend):
    def forward(self, q, k, v, layer_idx, metadata, kv_cache):
        # Write new tokens before computing attention against [cached + new] KV.
        kv_cache.write(layer_idx, k, v, metadata.slot_mapping)
        k_cache, v_cache = kv_cache.get_layer_cache(layer_idx)
        outputs = []
        for i in range(len(metadata.seq_ids)):
            start = int(metadata.query_start_loc[i].item())
            end = int(metadata.query_start_loc[i + 1].item())
            seq_len = int(metadata.seq_lens[i].item())
            q_i = q[start:end].transpose(0, 1)  # [Q_heads, Q_tokens, head_dim]
            num_blocks = (seq_len + kv_cache.config.block_size - 1) // kv_cache.config.block_size
            remaining = seq_len
            keys, values = [], []
            for block_id in metadata.block_table[i, :num_blocks].tolist():
                take = min(remaining, kv_cache.config.block_size)
                keys.append(k_cache[block_id, :take])
                values.append(v_cache[block_id, :take])
                remaining -= take
            k_i = torch.cat(keys, dim=0).transpose(0, 1)
            v_i = torch.cat(values, dim=0).transpose(0, 1)
            num_q_heads, num_kv_heads = q_i.shape[0], k_i.shape[0]
            if num_q_heads % num_kv_heads:
                raise ValueError("Q heads must be a multiple of KV heads")
            if num_q_heads != num_kv_heads:
                n = num_q_heads // num_kv_heads
                k_i = k_i.repeat_interleave(n, dim=0)
                v_i = v_i.repeat_interleave(n, dim=0)
            scores = q_i @ k_i.transpose(-2, -1) / math.sqrt(q_i.shape[-1])
            query_positions = metadata.positions[start:end]
            key_positions = torch.arange(seq_len, device=q.device)
            causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores.float(), dim=-1).to(v_i.dtype)
            outputs.append((probs @ v_i).transpose(0, 1))
        return torch.cat(outputs, dim=0)
