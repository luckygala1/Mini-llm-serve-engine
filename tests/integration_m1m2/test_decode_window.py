"""Bounded decode windows: CPU lifecycle tests and small real CUDA checks.

CPU fakes verify scheduling/readback ownership, not GPU numerical correctness.
The CUDA tests exercise the real captured hybrid model without a 27B load.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.cuda_graph_inputs import StaticDecodeInputs
from mini_llm.engine.cuda_graph_runner import DecodeGraphSession
from mini_llm.engine.prepared_batch import GraphDecodeBatch, GraphDecodeWindow
from mini_llm.engine.scheduler import SchedulerOutput
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.sampling_params import SamplingParams


GREEDY = SamplingParams(temperature=0)


def make_engine(config, *, device="cpu", graph=False, window=4, blocks=16):
    torch.manual_seed(214)
    attention = GraphPagedAttentionBackend() if device == "cuda" else NaivePagedAttentionBackend()
    model = Qwen35ForCausalLM(config, attention, gdn_backend="reference")
    engine = assemble_hybrid_engine(
        model, config, device=device, dtype=torch.float32,
        block_size=2, num_blocks=blocks, max_num_seqs=1, max_num_batched_tokens=16,
    )
    if graph:
        engine.model_runner.enable_decode_graph(
            max_blocks=8, warmup_steps=2, max_window_steps=window,
        )
    return engine


def prefill(engine, *, seq_id=101, max_new_tokens=10):
    seq = Sequence(seq_id, "window test", [2, 5, 7], max_new_tokens=max_new_tokens)
    engine.add_request(seq)
    engine.step(GREEDY)
    assert seq.num_computed_tokens == 3
    assert len(seq.output_token_ids) == 1
    return seq


class FakeWindowSession:
    """Return distinct saved outputs, so reusing the final output is visible."""

    check_finite = False

    def __init__(self, runner, seq, events, tokens=None):
        self.runner = runner
        self.seq = seq
        self.events = events
        self.tokens = tokens
        self.windows = []
        self.feedback_ready = True

    def replay_window(self, batch, num_steps):
        assert isinstance(batch, GraphDecodeBatch)
        assert batch.position == self.seq.num_computed_tokens
        block_size = self.runner.kv_cache.block_manager.block_size
        required = (batch.position + num_steps + block_size - 1) // block_size
        # All pages must exist before the first replay, including future pages.
        assert len(batch.block_table) >= required
        assert tuple(self.seq.block_table) == batch.block_table
        assert self.runner.gdn_states.processed_tokens[self.seq.seq_id] == batch.position
        self.windows.append((batch.position, num_steps, batch.block_table))
        self.events.append("replay_window")
        values = (self.tokens[:num_steps] if self.tokens is not None
                  else list(range(batch.position + 10, batch.position + 10 + num_steps)))
        return torch.zeros(1, 41), torch.tensor(values, dtype=torch.long)

    def invalidate_feedback(self):
        self.feedback_ready = False

    def close(self):
        assert "wait" in self.events
        self.events.append("close")


def install_fake_window(monkeypatch, engine, seq, *, max_blocks=8, tokens=None):
    runner = engine.model_runner
    runner.decode_graph_enabled = True
    runner.decode_graph_max_blocks = max_blocks
    runner.decode_graph_max_window_steps = 4
    events, transfers = [], []
    session = FakeWindowSession(runner, seq, events, tokens)
    runner._graph_sessions[seq.seq_id] = session

    def enqueue(history):
        assert not runner._token_readback_pending
        assert runner.gdn_states.processed_tokens[seq.seq_id] == seq.num_computed_tokens
        events.append("enqueue")
        transfers.append(history.clone())
        runner._token_readback_pending = True

    def wait():
        assert runner._token_readback_pending
        assert runner.gdn_states.processed_tokens[seq.seq_id] == seq.num_computed_tokens
        events.append("wait")
        runner._token_readback_pending = False
        runner._window_readback_complete = True
        return transfers[-1].tolist()

    monkeypatch.setattr(runner, "enqueue_graph_token_readback", enqueue)
    monkeypatch.setattr(runner, "wait_graph_token_readback", wait)
    return session, events, transfers


def test_window_reserves_cross_block_pages_and_collects_once(monkeypatch, tiny_config):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    initial_output = list(seq.output_token_ids)
    session, events, transfers = install_fake_window(monkeypatch, engine, seq)
    runner = engine.model_runner

    # A captured graph already sampled all tokens; Python must not resample them.
    def reject_sampling(*args, **kwargs):
        raise AssertionError("Window decode must consume captured GPU sampling")

    monkeypatch.setattr(engine.sampler, "sample", reject_sampling)
    first = engine.step_decode_window(GREEDY, max_steps=4)
    assert first == {"sampled_token_lists": {101: [13, 14, 15, 16]},
                     "executed_decode_steps": 4, "discarded_decode_tokens": 0,
                     "execution": "graph_window"}
    assert seq.output_token_ids == initial_output + [13, 14, 15, 16]
    assert seq.num_computed_tokens == runner.gdn_states.processed_tokens[101] == 7
    assert seq.num_uncomputed_tokens == 1
    assert events == ["replay_window", "enqueue", "wait"]
    assert len(session.windows[0][2]) == 4  # positions 3..6 cross two page boundaries
    assert runner._pending is None

    second = engine.step_decode_window(GREEDY, max_steps=4)
    assert second["sampled_token_lists"] == {101: [17, 18, 19, 20]}
    assert seq.num_computed_tokens == runner.gdn_states.processed_tokens[101] == 11
    assert seq.num_uncomputed_tokens == 1
    final = engine.step_decode_window(GREEDY, max_steps=4)
    assert final["sampled_token_lists"] == {101: [21]}
    assert final["executed_decode_steps"] == 1  # remaining max_new_tokens caps the window
    assert [size for _, size, _ in session.windows] == [4, 4, 1]
    assert [part.numel() for part in transfers] == [4, 4, 1]
    assert events.count("wait") == 3
    assert seq.finish_reason == "length"
    assert runner.decode_graph_stats["replays"] == 9
    assert runner.decode_graph_stats["windows"] == 3
    assert not runner.gdn_states.seq_to_slot
    assert not runner.kv_cache.block_manager.used_block_ids


@pytest.mark.parametrize("stop_at", [0, 2])
def test_window_eos_truncates_and_releases_only_after_collection(monkeypatch, tiny_config, stop_at):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    previous = list(seq.output_token_ids)
    tokens = [13, 17, 23, 29]
    seq.stop_token_ids = (tokens[stop_at],)
    _, events, _ = install_fake_window(monkeypatch, engine, seq, tokens=tokens)
    runner = engine.model_runner
    slot = runner.gdn_states.seq_to_slot[seq.seq_id]
    # Releasing a post-EOS state must clear it, never expose it to a new request.
    runner.gdn_states.conv[slot].fill_(99)
    runner.gdn_states.recurrent[slot].fill_(88)
    original_free = runner.free_sequence

    def free(request):
        assert events[-1] == "wait"
        assert runner.gdn_states.processed_tokens[seq.seq_id] == 7
        assert seq.num_computed_tokens == 3 + stop_at + 1
        assert seq.is_finished
        events.append("free")
        original_free(request)

    monkeypatch.setattr(runner, "free_sequence", free)
    result = engine.step_decode_window(GREEDY, max_steps=4)
    assert result["sampled_token_lists"] == {101: tokens[:stop_at + 1]}
    assert result["executed_decode_steps"] == 4
    assert result["discarded_decode_tokens"] == 3 - stop_at
    assert seq.output_token_ids == previous + tokens[:stop_at + 1]
    assert seq.finish_reason == "stop"
    assert seq.num_uncomputed_tokens == 1
    assert events == ["replay_window", "enqueue", "wait", "free", "close"]
    assert not seq.block_table and not runner._graph_sessions
    assert not runner.gdn_states.seq_to_slot and not runner.kv_cache.block_manager.used_block_ids
    assert torch.count_nonzero(runner.gdn_states.conv[slot]) == 0
    assert torch.count_nonzero(runner.gdn_states.recurrent[slot]) == 0
    new_slot = runner.gdn_states.acquire(202, 0)
    assert new_slot == slot and runner.gdn_states.processed_tokens[202] == 0
    assert all(not state.initialized for state in runner.gdn_states._views[202].values())
    runner.gdn_states.release(202)


def test_window_bucket_tail_then_explicit_eager_fallback(monkeypatch, tiny_config):
    engine = make_engine(tiny_config)
    seq = prefill(engine, max_new_tokens=6)
    session, events, _ = install_fake_window(monkeypatch, engine, seq, max_blocks=2)
    first = engine.step_decode_window(GREEDY, max_steps=4)
    assert first["execution"] == "graph_window" and first["executed_decode_steps"] == 1
    assert seq.num_computed_tokens == 4  # bucket contains four token positions
    following = engine.step_decode_window(GREEDY, max_steps=4)
    assert following["execution"] == "single_step"
    assert len(following["sampled_token_lists"][101]) == 1
    assert seq.num_computed_tokens == 5
    assert not session.feedback_ready
    assert events.count("replay_window") == 1
    engine.model_runner.free_sequence(seq)


@pytest.mark.parametrize("limit,expected", [("configured", 2), ("kv", 1), ("position", 1)])
def test_window_clips_before_allocation(monkeypatch, tiny_config, limit, expected):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    runner = engine.model_runner
    install_fake_window(monkeypatch, engine, seq)
    manager = runner.kv_cache.block_manager
    reserved = None
    if limit == "configured":
        runner.decode_graph_max_window_steps = 2
    elif limit == "kv":
        # Another resident reservation consumes all otherwise-free pages.
        reserved = Sequence(999, "reservation", [1])
        manager.ensure_capacity(reserved, len(manager.free_block_ids) * manager.block_size)
    else:
        runner.model.config = replace(tiny_config, max_position_embeddings=4)
    window = runner.prepare_graph_window(SchedulerOutput({101: 1}), {101: seq}, GREEDY, max_steps=4)
    assert isinstance(window, GraphDecodeWindow)
    assert window.num_steps == expected
    assert window.first_batch.seq_len == 4  # the first step's length, not the window end
    assert len(seq.block_table) == (3 + expected + 1) // 2
    runner._pending = None  # this preparation-only test never submitted device work
    runner.kv_cache.free_sequence(seq)
    runner.gdn_states.release(101)
    if reserved is not None:
        manager.free(reserved)


def test_window_cannot_reenter_or_commit_before_readback(monkeypatch, tiny_config):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    runner = engine.model_runner
    install_fake_window(monkeypatch, engine, seq)
    scheduled = SchedulerOutput({101: 1})
    window = runner.prepare_graph_window(scheduled, {101: seq}, GREEDY, max_steps=4)
    with pytest.raises(RuntimeError):
        runner.prepare_eager(scheduled, {101: seq}, GREEDY)
    _, history = runner.execute_graph_window(window, GREEDY)
    with pytest.raises(RuntimeError):
        runner.execute_graph_window(window, GREEDY)
    with pytest.raises(RuntimeError):
        runner.complete_graph_window(window)
    assert runner.gdn_states.processed_tokens[101] == 3
    runner.enqueue_graph_token_readback(history)
    runner.wait_graph_token_readback()
    runner.complete_graph_window(window)
    assert runner.gdn_states.processed_tokens[101] == 7
    assert runner._pending is None
    with pytest.raises(RuntimeError):
        runner.complete_graph_window(window)
    runner.free_sequence(seq)


def test_window_replay_failure_poisoning_prevents_resume(monkeypatch, tiny_config):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    runner = engine.model_runner
    session, _, _ = install_fake_window(monkeypatch, engine, seq)

    def fail(*args, **kwargs):
        raise RuntimeError("injected window replay failure")

    monkeypatch.setattr(session, "replay_window", fail)
    with pytest.raises(RuntimeError, match="injected window"):
        engine.step_decode_window(GREEDY, max_steps=4)
    assert runner._poisoned
    assert seq.num_computed_tokens == runner.gdn_states.processed_tokens[101] == 3
    with pytest.raises(RuntimeError):
        runner.prepare_eager(SchedulerOutput({101: 1}), {101: seq}, GREEDY)


def test_window_rejects_finite_mode_change_after_capture(monkeypatch, tiny_config):
    engine = make_engine(tiny_config)
    seq = prefill(engine)
    runner = engine.model_runner
    _, events, _ = install_fake_window(monkeypatch, engine, seq)
    runner.check_finite = True
    with pytest.raises(RuntimeError, match="finite"):
        engine.step_decode_window(GREEDY, max_steps=4)
    assert events == []  # The existing graph must not replay under changed assumptions.
    assert runner._poisoned
    assert seq.num_computed_tokens == runner.gdn_states.processed_tokens[101] == 3


@torch.inference_mode()
def test_decode_body_saves_history_and_remembers_intermediate_nonfinite():
    """Exercise tensor math on CPU; this does not claim CUDA capture coverage."""
    session = DecodeGraphSession.__new__(DecodeGraphSession)
    session.request_id = 101
    session.block_size = 2
    session.static_inputs = StaticDecodeInputs(101, 4, device="cpu")
    session.static_inputs.load_graph_batch(
        GraphDecodeBatch(101, 1, 3, 4, 3, 7, (1, 3, 4), (101,)),
        initialize_state=True, block_size=2,
    )
    session.output_tokens = torch.empty(4, dtype=torch.long)
    session.output_cursor = torch.zeros(1, dtype=torch.long)
    session.window_finite = torch.ones((), dtype=torch.bool)
    session.kv_cache, session.gdn_states = object(), object()
    seen = []

    def forward_decode_token(*, input_ids, positions, metadata, **kwargs):
        position, token = int(positions[0]), int(input_ids[0])
        seen.append((position, token, int(metadata.slot_mapping[0])))
        logits = torch.zeros(1, 16)
        logits[0, token + 1] = float("nan") if position == 4 else 10.0
        return logits

    session.model = SimpleNamespace(forward_decode_token=forward_decode_token)
    addresses = (session.output_tokens.data_ptr(), session.output_cursor.data_ptr(),
                 session.static_inputs.input_ids.data_ptr())
    for _ in range(3):
        last_logits, last_token = session._run_decode_step_static()
    assert seen == [(3, 1, 7), (4, 2, 8), (5, 3, 9)]
    assert session.output_tokens[:3].tolist() == [2, 3, 4]
    assert session.output_cursor.item() == 3
    assert last_token.tolist() == session.static_inputs.input_ids.tolist() == [4]
    assert session.static_inputs.positions.item() == 6
    assert session.static_inputs.seq_lens.item() == 7
    assert session.static_inputs.context_lens.item() == 6
    assert torch.isfinite(last_logits).all() and not session.window_finite
    session._reset_window_outputs()
    assert session.output_cursor.item() == 0 and session.window_finite
    assert addresses == (session.output_tokens.data_ptr(), session.output_cursor.data_ptr(),
                         session.static_inputs.input_ids.data_ptr())


def assert_matching_live_state(reference, actual, ref_seq, seq):
    assert ref_seq.output_token_ids == seq.output_token_ids
    assert ref_seq.num_computed_tokens == seq.num_computed_tokens
    ref_runner, runner = reference.model_runner, actual.model_runner
    ref_slot = ref_runner.gdn_states.seq_to_slot[ref_seq.seq_id]
    slot = runner.gdn_states.seq_to_slot[seq.seq_id]
    for name in ("conv", "recurrent"):
        torch.testing.assert_close(getattr(runner.gdn_states, name)[slot],
                                   getattr(ref_runner.gdn_states, name)[ref_slot],
                                   rtol=3e-4, atol=3e-4)
    count = seq.num_computed_tokens
    for name in ("k_cache", "v_cache"):
        ref_pool = getattr(ref_runner.kv_cache, name)[:, ref_seq.block_table].flatten(1, 2)
        pool = getattr(runner.kv_cache, name)[:, seq.block_table].flatten(1, 2)
        torch.testing.assert_close(pool[:, :count], ref_pool[:, :count], rtol=3e-4, atol=3e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real decode-window capture requires CUDA")
@pytest.mark.parametrize("window_size", [1, 4])
@torch.inference_mode()
def test_cuda_window_matches_eager_across_pages_and_two_windows(tiny_config, window_size):
    reference = make_engine(tiny_config, device="cuda")
    engine = make_engine(tiny_config, device="cuda", graph=True, window=4)
    ref_seq, seq = prefill(reference), prefill(engine)
    runner = engine.model_runner
    pointers = None
    for _ in range(2):
        output = engine.step_decode_window(GREEDY, max_steps=window_size)
        assert output["executed_decode_steps"] == window_size
        assert len(output["sampled_token_lists"][101]) == window_size
        for _ in range(window_size):
            reference.step(GREEDY)
        assert_matching_live_state(reference, engine, ref_seq, seq)
        session = runner._graph_sessions[101]
        current = (session.static_inputs.input_ids.data_ptr(),
                   session.static_inputs.positions.data_ptr(),
                   runner.kv_cache.k_cache.data_ptr(), runner.gdn_states.recurrent.data_ptr())
        if pointers is not None:
            assert current == pointers
        pointers = current
    while not seq.is_finished:
        output = engine.step_decode_window(GREEDY, max_steps=window_size)
        for _ in range(output["executed_decode_steps"]):
            reference.step(GREEDY)
    assert ref_seq.output_token_ids == seq.output_token_ids
    assert runner.decode_graph_stats["captures"] == 1
    assert runner.decode_graph_stats["replays"] == 9
    assert not runner._graph_sessions and not runner.gdn_states.seq_to_slot
    assert not runner.kv_cache.block_manager.used_block_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real decode-window EOS requires CUDA")
@torch.inference_mode()
def test_cuda_window_eos_discards_suffix_and_releases_state(tiny_config):
    reference = make_engine(tiny_config, device="cuda")
    engine = make_engine(tiny_config, device="cuda", graph=True, window=4)
    ref_seq, seq = prefill(reference), prefill(engine)
    reference.step(GREEDY)
    eos = ref_seq.output_token_ids[-1]
    seq.stop_token_ids = (eos,)
    output = engine.step_decode_window(GREEDY, max_steps=4)
    assert output["sampled_token_lists"] == {101: [eos]}
    assert output["executed_decode_steps"] == 4
    assert output["discarded_decode_tokens"] == 3
    assert seq.finish_reason == "stop" and seq.num_computed_tokens == 4
    runner = engine.model_runner
    assert not runner.gdn_states.seq_to_slot and not runner._graph_sessions
    assert not runner.kv_cache.block_manager.used_block_ids
    assert torch.count_nonzero(runner.gdn_states.conv).item() == 0
    assert torch.count_nonzero(runner.gdn_states.recurrent).item() == 0
    reference.model_runner.free_sequence(ref_seq)
