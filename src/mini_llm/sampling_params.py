"""采样参数定义。"""
from dataclasses import dataclass


@dataclass
class SamplingParams:

    temperature: float = 1.0

    top_k: int = -1

    top_p: float = 1.0

    max_tokens: int = 128