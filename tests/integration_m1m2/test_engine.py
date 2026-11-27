from copy import deepcopy
import torch
import pytest
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.prepared_batch import GraphDecodeBatch, PreparedBatch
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
        batch = runner.prepare_eager(SchedulerOutput({1: n}), {1: seq})
        outputs.append(runner.execute_eager(batch).clone())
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
    batch = runner.prepare_eager(SchedulerOutput({1: 2}), {1: seq})
    with torch.inference_mode():
        runner.execute_eager(batch)
    with pytest.raises(RuntimeError, match="exactly once"):
        runner.execute_eager(batch)


def test_failure_poisoning_prevents_reusing_partial_state(tiny_config, monkeypatch):
    engine = make_engine(tiny_config)
    runner = engine.model_runner
    seq = Sequence(1, "", [3, 4], max_new_tokens=1)
    batch = runner.prepare_eager(SchedulerOutput({1: 2}), {1: seq})
    def fail(**kwargs):
        raise RuntimeError("injected forward failure")
    monkeypatch.setattr(runner.model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        runner.execute_eager(batch)
    assert runner.gdn_states.processed_tokens[1] == 0
    with pytest.raises(RuntimeError, match="failed"):
        runner.prepare_eager(SchedulerOutput({1: 2}), {1: seq})



def test_prepare_graph_decode_returns_python_only_batch(tiny_config):
    engine = make_engine(tiny_config, chunk=1, slots=1)
    runner = engine.model_runner
    runner.decode_graph_enabled = True
    runner.decode_graph_max_blocks = 4
    seq = Sequence(77, "graph", [2, 5, 7], max_new_tokens=2)
    seq.num_computed_tokens = 3
    seq.output_token_ids.append(19)
    runner.gdn_states.acquire(77, 0)
    runner.gdn_states.commit(77, 0, 3)
    scheduled = SchedulerOutput({77: 1})
    sampling = SamplingParams(temperature=0)
    assert runner.can_use_decode_graph(scheduled, {77: seq}, sampling)
    batch = runner.prepare_graph_decode(scheduled, {77: seq}, sampling)
    assert isinstance(batch, GraphDecodeBatch)
    assert batch.seq_id == 77 and batch.input_token_id == 19
    assert batch.position == 3 and batch.seq_len == 4 and batch.context_len == 3
    assert batch.block_table == tuple(seq.block_table)
    assert batch.initial_slot == seq.block_table[1] * 2 + 1
    assert not any(torch.is_tensor(value) for value in batch.__dict__.values())
    runner._pending = None
    runner.kv_cache.free_sequence(seq)
    runner.gdn_states.release(seq.seq_id)


def test_non_greedy_graph_enabled_keeps_eager_prepared_batch(tiny_config):
    engine = make_engine(tiny_config, chunk=1, slots=1)
    runner = engine.model_runner
    runner.decode_graph_enabled = True
    runner.decode_graph_max_blocks = 4
    seq = Sequence(78, "eager", [2, 5, 7], max_new_tokens=2)
    seq.num_computed_tokens = 3
    seq.output_token_ids.append(19)
    runner.gdn_states.acquire(78, 0)
    runner.gdn_states.commit(78, 0, 3)
    scheduled = SchedulerOutput({78: 1})
    sampling = SamplingParams(temperature=0.8)
    assert not runner.can_use_decode_graph(scheduled, {78: seq}, sampling)
    with pytest.raises(ValueError):
        runner.prepare_graph_decode(scheduled, {78: seq}, sampling)
    assert runner._pending is None
    batch = runner.prepare_eager(scheduled, {78: seq}, sampling)
    assert isinstance(batch, PreparedBatch)
    runner._pending = None
    runner.kv_cache.free_sequence(seq)
    runner.gdn_states.release(seq.seq_id)


def test_engine_graph_token_readback_precedes_eos_release(tiny_config, monkeypatch):
    """CPU control-flow test: the Session and asynchronous readback are simulated."""
    engine = make_engine(tiny_config, slots=1)
    runner = engine.model_runner
    seq = Sequence(90, "graph routing", [2, 5, 7], max_new_tokens=4)
    engine.add_request(seq)
    greedy = SamplingParams(temperature=0)
    engine.step(greedy)
    prompt_output = list(seq.output_token_ids)
    start = seq.num_computed_tokens

    runner.decode_graph_enabled = True
    runner.decode_graph_max_blocks = 4
    seq.stop_token_ids = (23,)
    # A different argmax makes accidental resampling observable.
    graph_logits = torch.zeros(1, tiny_config.vocab_size)
    graph_token = torch.tensor([23], dtype=torch.long)
    events = []

    class FakeGraphSession:
        check_finite = False

        def replay(self, batch):
            assert isinstance(batch, GraphDecodeBatch)
            assert batch.position == start
            events.append("replay")
            return graph_logits, graph_token

        def close(self):
            events.append("close")

    runner._graph_sessions[seq.seq_id] = FakeGraphSession()

    def reject_python_sampling(*args, **kwargs):
        raise AssertionError("Graph Decode must return its own sampled token")

    def enqueue(tokens):
        assert tokens is graph_token
        assert seq.num_computed_tokens == start
        assert runner.gdn_states.processed_tokens[seq.seq_id] == start + 1
        events.append("enqueue")

    def wait():
        assert seq.num_computed_tokens == start + 1
        assert seq.output_token_ids == prompt_output
        assert not seq.is_finished
        events.append("wait")
        return [23]

    original_append = seq.append_token
    original_free = runner.free_sequence

    def append(token_id):
        assert events[-1] == "wait"
        events.append("append")
        original_append(token_id)

    def free(request):
        assert request is seq and seq.is_finished
        assert events[-1] == "append"
        events.append("free")
        original_free(request)

    monkeypatch.setattr(engine.sampler, "sample", reject_python_sampling)
    monkeypatch.setattr(runner, "enqueue_graph_token_readback", enqueue)
    monkeypatch.setattr(runner, "wait_graph_token_readback", wait)
    monkeypatch.setattr(seq, "append_token", append)
    monkeypatch.setattr(runner, "free_sequence", free)

    result = engine.step(greedy)

    assert result == {"sampled_tokens": {90: 23}}
    assert events == ["replay", "enqueue", "wait", "append", "free", "close"]
    assert seq.finish_reason == "stop"
    assert not runner._graph_sessions
    assert not runner.gdn_states.seq_to_slot
    assert not runner.kv_cache.block_manager.used_block_ids


def test_eager_fallback_invalidates_feedback_before_graph_resume(tiny_config, monkeypatch):
    """Resuming Graph after Eager must use the new CPU token and position."""
    engine = make_engine(tiny_config, slots=1)
    runner = engine.model_runner
    seq = Sequence(91, "fallback", [2, 5, 7], max_new_tokens=5)
    engine.add_request(seq)
    greedy = SamplingParams(temperature=0)
    engine.step(greedy)
    start = seq.num_computed_tokens
    runner.decode_graph_enabled = True
    runner.decode_graph_max_blocks = 4
    resumed = []

    class ExistingGraphSession:
        check_finite = False
        feedback_ready = True

        def invalidate_feedback(self):
            self.feedback_ready = False

        def replay(self, batch):
            assert not self.feedback_ready
            resumed.append((batch.input_token_id, batch.position))
            self.feedback_ready = True
            return torch.zeros(1, tiny_config.vocab_size), torch.tensor([11])

        def close(self):
            pass

    session = ExistingGraphSession()
    runner._graph_sessions[seq.seq_id] = session
    engine.step(SamplingParams(temperature=0.8))
    assert not session.feedback_ready
    assert seq.num_computed_tokens == start + 1
    assert runner.gdn_states.processed_tokens[seq.seq_id] == start + 1
    expected_input = (seq.output_token_ids[-1], seq.num_computed_tokens)

    received = []
    monkeypatch.setattr(runner, "enqueue_graph_token_readback", received.append)
    monkeypatch.setattr(runner, "wait_graph_token_readback", lambda: received.pop().tolist())
    result = engine.step(greedy)

    assert resumed == [expected_input]
    assert result == {"sampled_tokens": {91: 11}}
    assert runner.gdn_states.processed_tokens[seq.seq_id] == start + 2
    assert runner.decode_graph_stats["eager_fallbacks"] == 1
    assert runner.decode_graph_stats["replays"] == 1
    runner.free_sequence(seq)


def test_tail_tile_mixed_prefill_preserves_logits_and_state(tiny_config):
    def exercise(compact):
        runner = make_engine(tiny_config, chunk=40).model_runner
        runner.prefill_tail_tile = compact
        seqs = {8: Sequence(8, "", [6] * 22, max_new_tokens=4),
                3: Sequence(3, "", [2, 4, 7], max_new_tokens=4)}
        outputs, head_rows, kv = [], [], []
        def record_rows(module, args):
            head_rows.append(args[0].shape[0])
        hook = runner.model.lm_head.register_forward_pre_hook(record_rows)
        try:
            for plan in ({8: 2}, {3: 3, 8: 2}, {8: 18, 3: 1}):
                batch = runner.prepare_eager(SchedulerOutput(plan), seqs)
                logits = runner.execute_eager_for_sampling(batch, SamplingParams(temperature=0))
                outputs.append((list(batch.sample_seq_ids), logits.clone()))
                for sid, count in plan.items():
                    seqs[sid].num_computed_tokens += count
                for sid, row in zip(batch.sample_seq_ids, logits):
                    seqs[sid].append_token(int(row.argmax()))
                for cache in (runner.kv_cache.k_cache, runner.kv_cache.v_cache):
                    kv.append(cache.flatten(1, 2)[:, batch.attention_metadata.slot_mapping.long()].clone())
        finally:
            hook.remove()
        return outputs, head_rows, kv, runner.gdn_states

    ref, full_rows, ref_kv, ref_states = exercise(False)
    got, tail_rows, got_kv, got_states = exercise(True)
    assert full_rows == [2, 3, 2, 18, 1]
    assert tail_rows == [3, 16, 1]
    for (ids, rows), (expected_ids, expected_rows) in zip(got, ref):
        assert ids == expected_ids
        torch.testing.assert_close(rows, expected_rows)
    assert [ids for ids, _ in got] == [[], [3], [8, 3]]
    for a, b in zip(ref_kv, got_kv):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert got_states.processed_tokens == ref_states.processed_tokens == {8: 22, 3: 4}
    for attr in ("conv", "recurrent"):
        torch.testing.assert_close(getattr(got_states, attr), getattr(ref_states, attr), rtol=0, atol=0)


def test_tail_tile_keeps_full_logits_for_direct_and_finite_checks(tiny_config):
    runner = make_engine(tiny_config, chunk=32).model_runner
    runner.prefill_tail_tile = True
    seq = Sequence(1, "", [2] * 18, max_new_tokens=2)
    batch = runner.prepare_eager(SchedulerOutput({1: 18}), {1: seq})
    full = runner.execute_eager(batch)
    assert full.shape == (18, tiny_config.vocab_size)
    runner.free_sequence(seq)
    runner.check_finite = True
    batch = runner.prepare_eager(SchedulerOutput({1: 18}), {1: seq})
    rows = []
    hook = runner.model.lm_head.register_forward_pre_hook(lambda m, args: rows.append(args[0].shape[0]))
    try:
        sampled = runner.execute_eager_for_sampling(batch, SamplingParams(temperature=0))
    finally:
        hook.remove()
    assert rows == [18]
    torch.testing.assert_close(sampled, full[-1:])
