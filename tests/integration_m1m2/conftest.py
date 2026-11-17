import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import torch
import pytest
from mini_llm.models.qwen3_5.config import Qwen35Config


@pytest.fixture
def tiny_config():
    return Qwen35Config(hidden_size=16, intermediate_size=32, vocab_size=41,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
        linear_value_head_dim=4, linear_conv_kernel_dim=4, max_position_embeddings=128,
        partial_rotary_factor=0.5)


def pytest_sessionstart(session):
    torch.set_num_threads(1)
