import torch

from transformers import AutoConfig, AutoTokenizer

from mini_llm.attention.naive import NaivePagedAttentionBackend

from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import (
    KVCacheConfig,
    KVCacheManager,
)

from mini_llm.engine.scheduler import Scheduler
from mini_llm.engine.model_runner import ModelRunner
from mini_llm.engine.llm_engine import LLMEngine

from mini_llm.sampler import Sampler

from mini_llm.models.qwen2_5.model import Qwen2ForCausalLM
from mini_llm.models.qwen2_5.loader import load_qwen2_weights



def build_engine(
    model_path: str,
    device: str = "cuda",
    block_size: int = 16,
    num_blocks: int = 512,
):

    # ==========================
    # Model Config
    # ==========================

    config = AutoConfig.from_pretrained(
        model_path
    )


    dtype = (
        torch.bfloat16
        if device.startswith("cuda")
        else torch.float32
    )


    # ==========================
    # Attention Backend
    # ==========================

    attention_backend = (
        NaivePagedAttentionBackend()
    )


    # ==========================
    # Model
    # ==========================

    model = Qwen2ForCausalLM(
        config,
        attention_backend
    )


    load_qwen2_weights(
        model,
        model_path
    )


    model = (
        model
        .to(
            device=device,
            dtype=dtype
        )
        .eval()
    )


    # ==========================
    # KV Cache
    # ==========================

    block_manager = BlockManager(
        num_blocks,
        block_size,
        enable_prefix_cache=True
    )


    kv_cache_manager = KVCacheManager(
        KVCacheConfig(

            num_layers=config.num_hidden_layers,

            num_blocks=num_blocks,

            block_size=block_size,

            num_kv_heads=config.num_key_value_heads,

            head_dim=getattr(
                config,
                "head_dim",
                config.hidden_size //
                config.num_attention_heads
            ),

            dtype=dtype,

            device=device,
        ),

        block_manager
    )


    # ==========================
    # Scheduler
    # ==========================

    scheduler = Scheduler(

        max_num_seqs=32,

        max_num_batched_tokens=4096,

        block_manager=block_manager

    )


    # ==========================
    # Model Runner
    # ==========================

    model_runner = ModelRunner(

        model,

        kv_cache_manager,

        device=device

    )


    # ==========================
    # LLM Engine
    # ==========================

    engine = LLMEngine(

        scheduler,

        model_runner,

        Sampler()

    )


    return engine, config