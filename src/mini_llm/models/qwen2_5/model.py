"""Qwen2.5 decoder with our own AttentionBackend and KV runtime.
Weights keep HuggingFace Qwen2 key names for load_state_dict compatibility.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        x = hidden_states.float()
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return self.weight * normed.to(dtype)


class Qwen2RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, rope_theta):
        super().__init__()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions, dtype):
        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Qwen2Attention(nn.Module):
    def __init__(self, config, layer_idx, attention_backend):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        rope_params = getattr(config, "rope_parameters", None)

        rope_theta = (
            rope_params.get("rope_theta")
            if isinstance(rope_params, dict)
            else None
        )

        if rope_theta is None:
            rope_theta = getattr(config, "rope_theta", None)

        if rope_theta is None:
            raise ValueError("Qwen2 config does not specify rope_theta")

        self.rotary_emb = Qwen2RotaryEmbedding(
            self.head_dim,
            rope_theta,
        )
        self.attention_backend = attention_backend

    def forward(self, hidden_states, positions, attention_metadata, kv_cache):
        total_tokens = hidden_states.size(0)
        q = self.q_proj(hidden_states).view(total_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(total_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(total_tokens, self.num_kv_heads, self.head_dim)
        cos, sin = self.rotary_emb(positions, q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        output = self.attention_backend.forward(q, k, v, self.layer_idx, attention_metadata, kv_cache)
        return self.o_proj(output.reshape(total_tokens, -1))


class Qwen2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, attention_backend):
        super().__init__()
        self.self_attn = Qwen2Attention(config, layer_idx, attention_backend)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, positions, attention_metadata, kv_cache):
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), positions, attention_metadata, kv_cache)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


class Qwen2Model(nn.Module):
    def __init__(self, config, attention_backend):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen2DecoderLayer(config, i, attention_backend)
                                     for i in range(config.num_hidden_layers)])
        self.norm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids, positions, attention_metadata, kv_cache):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, attention_metadata, kv_cache)
        return self.norm(hidden_states)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config, attention_backend):
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config, attention_backend)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, 'tie_word_embeddings', False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions, attention_metadata, kv_cache):
        hidden_states = self.model(input_ids, positions, attention_metadata, kv_cache)
        return self.lm_head(hidden_states)
