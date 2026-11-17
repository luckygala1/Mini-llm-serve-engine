from copy import deepcopy
import torch
import pytest
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.scheduler import SchedulerOutput
from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams


def make_engine(cfg, chunk=16, slots=2):
    torch.manual_seed(24)
    model = Qwen35ForCausalLM(cfg, NaivePagedAttentionBackend(), gdn_backend="reference")
    return assemble_hybrid_engine(model, cfg, device="cpu", dtype=torch.float32,
                                  block_size=2, num_blocks=32, max_num_seqs=slots,
                                  max_num_batched_tokens=chunk)


@torch.inference_mode()
def direct_prompt(engine, prompt, pieces):
    runner = engine.model_runner
    seq = Sequence(1, "test", prompt, max_new_tokens=4)
    outputs = []
    for n in pieces:
        batch = runner.prepare_inputs(SchedulerOutput({1: n}), {1: seq})
        outputs.append(runner.execute(batch).clone())
        seq.num_computed_tokens += n
    assert seq.num_computed_tokens == len(prompt)
    return torch.cat(outputs), seq


def test_chunked_prefill_matches_tokenwise(tiny_config):
    full, chunked, stepped = (make_engine(tiny_config) for _ in range(3))
    prompt = [2, 5, 7, 3, 11]
    a, _ = direct_prompt(full, prompt, [5])
    b, _ = direct_prompt(chunked, prompt, [2, 3])
    c, _ = direct_prompt(stepped, prompt, [1] * 5)
    torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(a, c, rtol=3e-5, atol=3e-5)
    assert full.model_runner.kv_cache.config.num_layers == 1
    assert len(full.model_runner.model.layers) == 4
    for layer in tiny_config.gdn_layers:
        torch.testing.assert_close(full.model_runner.gdn_states.get(1, layer).recurrent,
                                   stepped.model_runner.gdn_states.get(1, layer).recurrent,
                                   rtol=3e-5, atol=3e-5)


def generate(engine, sequences):
    for seq in sequences:
        engine.add_request(seq)
    for _ in range(50):
        if all(s.is_finished for s in sequences):
            break
        engine.step(SamplingParams(temperature=0))
    assert all(s.is_finished for s in sequences)
    return [s.output_token_ids for s in sequences]


def test_scheduler_requests_are_isolated_and_released(tiny_config):
    a, b = [2, 4, 6, 8, 10], [3, 5, 7]
    expected = []
    for idx, prompt in enumerate([a, b]):
        expected += generate(make_engine(tiny_config, chunk=2), [Sequence(idx, "", prompt, max_new_tokens=4)])
    engine = make_engine(tiny_config, chunk=3, slots=2)
    seqs = [Sequence(10, "", a, max_new_tokens=4), Sequence(11, "", b, max_new_tokens=4)]
    assert generate(engine, seqs) == expected
    assert not engine.model_runner.gdn_states.seq_to_slot
    assert not engine.scheduler.block_manager.used_block_ids
    assert all(not s.block_table for s in seqs)
    # A later request must not inherit prior GDN state or obsolete KV mappings.
    assert generate(engine, [Sequence(12, "", a, max_new_tokens=4)])[0] == expected[0]


def test_prefix_reuse_fails_closed(tiny_config):
    engine = make_engine(tiny_config)
    engine.scheduler.block_manager.enable_prefix_cache = True
    seq = Sequence(1, "", [3, 4], max_new_tokens=1)
    engine.add_request(seq)
    with pytest.raises(RuntimeError, match="prefix"):
        engine.step(SamplingParams(temperature=0))


def test_duplicate_ids_and_empty_capacity_fail(tiny_config):
    engine = make_engine(tiny_config)
    engine.add_request(Sequence(1, "", [1, 2], max_new_tokens=1))
    with pytest.raises(ValueError, match="Duplicate"):
        engine.add_request(Sequence(1, "", [1, 2], max_new_tokens=1))
    with pytest.raises(ValueError, match="capacity"):
        engine.add_request(Sequence(2, "", list(range(30)), max_new_tokens=40))


def test_same_prepared_batch_cannot_execute_twice(tiny_config):
    engine = make_engine(tiny_config)
    seq = Sequence(1, "", [3, 4], max_new_tokens=1)
    runner = engine.model_runner
    batch = runner.prepare_inputs(SchedulerOutput({1: 2}), {1: seq})
    with torch.inference_mode():
        runner.execute(batch)
    with pytest.raises(RuntimeError, match="exactly once"):
        runner.execute(batch)


def test_failure_poisoning_prevents_reusing_partial_state(tiny_config, monkeypatch):
    engine = make_engine(tiny_config)
    runner = engine.model_runner
    seq = Sequence(1, "", [3, 4], max_new_tokens=1)
    batch = runner.prepare_inputs(SchedulerOutput({1: 2}), {1: seq})
    def fail(**kwargs):
        raise RuntimeError("injected forward failure")
    monkeypatch.setattr(runner.model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        runner.execute(batch)
    assert runner.gdn_states.processed_tokens[1] == 0
    with pytest.raises(RuntimeError, match="failed"):
        runner.prepare_inputs(SchedulerOutput({1: 2}), {1: seq})
