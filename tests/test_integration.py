from types import SimpleNamespace
import torch
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheManager, KVCacheConfig
from mini_llm.engine.sequence import Sequence
from mini_llm.engine.scheduler import Scheduler
from mini_llm.engine.model_runner import ModelRunner
from mini_llm.engine.llm_engine import LLMEngine
from mini_llm.models.qwen2_5.model import Qwen2ForCausalLM
from mini_llm.sampler import Sampler
from mini_llm.sampling_params import SamplingParams


def config():
    return SimpleNamespace(vocab_size=64, hidden_size=16, intermediate_size=32,
                           num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, rope_theta=10000.,
                           rms_norm_eps=1e-6, tie_word_embeddings=True)


def make_engine(model=None, budget=8, cache=False, block_size=4):
    torch.manual_seed(9)
    model = model if model is not None else Qwen2ForCausalLM(config(), NaivePagedAttentionBackend())
    blocks = BlockManager(32, block_size, enable_prefix_cache=cache)
    kv = KVCacheManager(KVCacheConfig(2, 32, block_size, 2, 4, torch.float32, 'cpu'), blocks)
    scheduler = Scheduler(3, budget, blocks)
    engine = LLMEngine(scheduler, ModelRunner(model, kv, device='cpu'), Sampler())
    return engine, blocks, kv


def test_single_request_decode():
    engine, blocks, kv = make_engine()
    seq = Sequence(0, 'hi', [1, 2, 3, 4, 5, 6], max_new_tokens=3)
    engine.add_request(seq)
    for _ in range(10):
        if seq.is_finished:
            break
        engine.step(SamplingParams(temperature=0))
    assert seq.is_finished
    assert seq.finish_reason == 'length'
    assert len(seq.output_token_ids) == 3
    assert not seq.block_table
    assert not blocks.used_block_ids


def test_two_requests_flattened_logits_indices():
    engine, _, _ = make_engine(budget=5)
    a = Sequence(0, 'a', [1, 2], max_new_tokens=2)
    b = Sequence(1, 'b', [3, 4, 5, 6, 7, 8], max_new_tokens=2)
    engine.add_request(a)
    engine.add_request(b)
    scheduled = engine.scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {0: 2, 1: 3}
    batch = engine.model_runner.prepare_eager(scheduled, {0: a, 1: b})
    assert batch.attention_metadata.query_start_loc.tolist() == [0, 2, 5]
    assert batch.logits_indices.tolist() == [1]
    # The rest of the run uses the already allocated blocks from this dry preparation.
    for _ in range(8):
        if a.is_finished and b.is_finished:
            break
        engine.step(SamplingParams(temperature=0))
    assert a.is_finished and b.is_finished


def test_prefill_chunking_matches_uncut_forward():
    torch.manual_seed(17)
    model1 = Qwen2ForCausalLM(config(), NaivePagedAttentionBackend())
    model2 = Qwen2ForCausalLM(config(), NaivePagedAttentionBackend())
    model2.load_state_dict(model1.state_dict())
    full, _, _ = make_engine(model1, budget=32)
    chunked, _, _ = make_engine(model2, budget=3)
    prompt = [1, 2, 3, 4, 5, 6, 7]
    outputs = []
    for eng in (full, chunked):
        seq = Sequence(0, 'p', prompt, max_new_tokens=1)
        eng.add_request(seq)
        logits_final = None
        while seq.num_computed_tokens < len(prompt):
            scheduled = eng.scheduler.schedule()
            batch = eng.model_runner.prepare_eager(scheduled, {0: seq})
            logits = eng.model_runner.execute_eager(batch)
            eng.scheduler.mark_computed(scheduled)
            if batch.logits_indices.numel():
                logits_final = logits.index_select(0, batch.logits_indices)
        outputs.append(logits_final)
    assert torch.allclose(outputs[0], outputs[1], atol=1e-5, rtol=1e-5)


def test_prefix_cached_suffix():
    engine, blocks, _ = make_engine(cache=True)
    a = Sequence(0, 'A', [1, 2, 3, 4, 5, 6], max_new_tokens=1)
    engine.add_request(a)
    while not a.is_finished:
        engine.step(SamplingParams(temperature=0))
    b = Sequence(1, 'B', [1, 2, 3, 4, 9, 10], max_new_tokens=1)
    engine.add_request(b)
    scheduled = engine.scheduler.schedule()
    assert b.num_cached_tokens == 4
    assert b.num_computed_tokens == 4
    assert scheduled.num_scheduled_tokens == {1: 2}
    while not b.is_finished:
        engine.step(SamplingParams(temperature=0))
    assert b.is_finished
