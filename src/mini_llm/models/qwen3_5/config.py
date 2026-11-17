from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Qwen35Config:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    max_position_embeddings: int = 262144
    attention_bias: bool = False

    def __post_init__(self):
        for name in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "head_dim",
                     "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                     "linear_value_head_dim", "linear_conv_kernel_dim", "max_position_embeddings"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length differs from num_hidden_layers")
        if not set(self.layer_types) <= {"full_attention", "linear_attention"}:
            raise ValueError("Only full_attention and linear_attention are supported")
        if not self.attention_layers or not self.gdn_layers:
            raise ValueError("This backend expects the inspected hybrid architecture")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Invalid Attention head ratio")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("Invalid GDN head ratio")
        if not 0 < self.partial_rotary_factor <= 1 or self.rotary_dim % 2 or self.rotary_dim == 0:
            raise ValueError("Partial rotary dimensions must be positive and even")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("Invalid norm/RoPE parameters")

    @property
    def attention_layers(self):
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "full_attention")

    @property
    def gdn_layers(self):
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "linear_attention")

    @property
    def conv_dim(self):
        return (2 * self.linear_num_key_heads * self.linear_key_head_dim
                + self.linear_num_value_heads * self.linear_value_head_dim)

    @property
    def rotary_dim(self):
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_dict(cls, raw: dict):
        data = raw.get("text_config", raw)
        if data.get("model_type") != "qwen3_5_text":
            raise ValueError("Expected qwen3_5_text config; Qwen2.5 uses the existing backend")
        if data.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)):
            raise ValueError("Tied embeddings are outside the inspected checkpoint contract")
        if data.get("hidden_act", "silu") not in {"silu", "swish"}:
            raise ValueError("Only SiLU/Swish is supported")
        if data.get("output_gate_type", "swish") != "swish":
            raise ValueError("Unsupported GDN output gate")
        rope = data.get("rope_parameters", {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Only the checkpoint's default text RoPE is supported")
        names = cls.__dataclass_fields__
        values = {key: data[key] for key in names if key in data}
        values["layer_types"] = tuple(data["layer_types"])
        values["head_dim"] = data.get("head_dim", data["hidden_size"] // data["num_attention_heads"])
        values["rope_theta"] = rope.get("rope_theta", data.get("rope_theta", 10000000.0))
        values["partial_rotary_factor"] = rope.get("partial_rotary_factor", data.get("partial_rotary_factor", 0.25))
        return cls(**values)

    @classmethod
    def from_path(cls, model_dir: str | Path):
        return cls.from_dict(json.loads((Path(model_dir) / "config.json").read_text()))
