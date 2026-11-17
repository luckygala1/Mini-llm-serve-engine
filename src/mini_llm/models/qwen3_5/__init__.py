"""Qwen hybrid text backend used by the Qwen3.8 project checkpoint.

M1/M2 implementation: Eager paged Attention plus request-owned GDN state.
This module does not call transformers.generate or HF's whole-model forward.
"""
from .config import Qwen35Config
from .model import Qwen35ForCausalLM

__all__ = ["Qwen35Config", "Qwen35ForCausalLM"]
