"""Focused state-restore and full-model replay checks for opt-in Decode Graph.

The CUDA test is intentionally small; real 27B profiling belongs to a separate
GPU acceptance run, never inferred from this test.
"""
from types import SimpleNamespace
import pytest
import torch

from mini_llm.engine.cuda_graph_runner import DecodeStateSnapshot


def test_snapshot_restores_only_current_kv_slot_and_all_gdn_layers():
    # Two attention layers; two physical requests occupy different slots.
    k = torch.arange(2 * 4 * 4 * 2 * 3, dtype=torch.float32).reshape(2, 4, 4, 2, 3)
    v = k + 1000
    kv = SimpleNamespace(k_cache=k.clone(), v_cache=v.clone())
    conv = torch.ones(2, 3, 5, 4, dtype=torch.float32)
    recurrent = torch.ones(2, 3, 2, 3, 3, dtype=torch.float32)
    flags = {3: SimpleNamespace(initialized=True), 7: SimpleNamespace(initialized=True)}
    gdn = SimpleNamespace(seq_to_slot={101: 1, 102: 0}, conv=conv,
                          recurrent=recurrent, _views={101: flags})
    slots = torch.tensor([9], dtype=torch.long)
    addresses = (kv.k_cache.data_ptr(), kv.v_cache.data_ptr(), conv.data_ptr(), recurrent.data_ptr())
    expected_k, expected_v = kv.k_cache.clone(), kv.v_cache.clone()
    expected_conv, expected_recurrent = conv.clone(), recurrent.clone()
    snap = DecodeStateSnapshot(kv, gdn, 101, slots)

    kv.k_cache.flatten(1, 2)[:, 9].fill_(-111)
    kv.v_cache.flatten(1, 2)[:, 9].fill_(-222)
    # Other slots should not be restored.
    kv.k_cache.flatten(1, 2)[:, 10].fill_(777)
    gdn.conv[1].fill_(99)
    gdn.recurrent[1].fill_(88)
    flags[3].initialized = False
    snap.restore()

    torch.testing.assert_close(kv.k_cache.flatten(1, 2)[:, 9], expected_k.flatten(1, 2)[:, 9])
    torch.testing.assert_close(kv.v_cache.flatten(1, 2)[:, 9], expected_v.flatten(1, 2)[:, 9])
    assert torch.all(kv.k_cache.flatten(1, 2)[:, 10] == 777)
    torch.testing.assert_close(gdn.conv, expected_conv)
    torch.testing.assert_close(gdn.recurrent, expected_recurrent)
    assert all(state.initialized for state in flags.values())
    assert addresses == (kv.k_cache.data_ptr(), kv.v_cache.data_ptr(), conv.data_ptr(), recurrent.data_ptr())


def test_snapshot_refuses_changed_request_slot():
    kv = SimpleNamespace(k_cache=torch.zeros(1, 2, 2, 1, 1),
                         v_cache=torch.zeros(1, 2, 2, 1, 1))
    flags = {0: SimpleNamespace(initialized=True)}
    gdn = SimpleNamespace(seq_to_slot={5: 0}, conv=torch.zeros(2, 1, 1, 1),
                          recurrent=torch.zeros(2, 1, 1, 1, 1), _views={5: flags})
    snap = DecodeStateSnapshot(kv, gdn, 5, torch.tensor([0], dtype=torch.long))
    gdn.seq_to_slot[5] = 1
    with pytest.raises(RuntimeError, match="GDN slot changed"):
        snap.restore()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Full-model CUDA Graph requires GPU")
@torch.inference_mode()
def test_tiny_full_model_graph_matches_eager(tiny_config):
    from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
    from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
    from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
    from mini_llm.engine.sequence import Sequence
    from mini_llm.sampling_params import SamplingParams

    def make_engine():
        torch.manual_seed(214)
        model = Qwen35ForCausalLM(tiny_config, GraphPagedAttentionBackend(), gdn_backend="reference")
        return assemble_hybrid_engine(model, tiny_config, device="cuda", dtype=torch.float32,
                                      block_size=4, num_blocks=16, max_num_seqs=1,
                                      max_num_batched_tokens=16)

    eager, graphed = make_engine(), make_engine()
    with pytest.raises(ValueError, match="requires prepared fused B/A gates"):
        graphed.model_runner.enable_decode_graph(gdn_ab_stream=True)
    assert not graphed.model_runner.decode_graph_enabled
    graphed.model_runner.enable_decode_graph(max_blocks=4, warmup_steps=2)
    generated = []
    graph_sampler_calls = {"count": 0}
    original_graph_sampler = graphed.sampler.sample
    def count_graph_sampler(logits, params):
        graph_sampler_calls["count"] += 1
        return original_graph_sampler(logits, params)
    graphed.sampler.sample = count_graph_sampler
    for engine in (eager, graphed):
        # Prompt length 3 makes Decode position 3; the next step crosses a KV block boundary.
        req = Sequence(101, "test", [2, 5, 7], max_new_tokens=4)
        engine.add_request(req)
        while not req.is_finished:
            engine.step(SamplingParams(temperature=0))
        generated.append(list(req.output_token_ids))
        assert not engine.model_runner.gdn_states.seq_to_slot
        assert not engine.scheduler.block_manager.used_block_ids
    assert generated[0] == generated[1]
    assert graphed.model_runner.decode_graph_stats["captures"] == 1
    assert graphed.model_runner.decode_graph_stats["replays"] == 3
    assert graph_sampler_calls["count"] == 1  # Prefill only; Decode sampling is captured.
    assert not graphed.model_runner._graph_sessions



def test_static_graph_inputs_update_block_table_without_resetting_gpu_state():
    from mini_llm.engine.cuda_graph_inputs import StaticDecodeInputs
    from mini_llm.engine.prepared_batch import GraphDecodeBatch

    static = StaticDecodeInputs(101, 4, device="cpu")
    first = GraphDecodeBatch(101, 17, 3, 4, 3, 15, (3,), (101,))
    static.load_graph_batch(first, initialize_state=True, block_size=4)
    pointers = tuple(t.data_ptr() for t in (
        static.input_ids, static.positions, static.seq_lens,
        static.context_lens, static.slot_mapping, static.block_table,
    ))
    static.input_ids.fill_(29)
    static.positions.fill_(4)
    static.seq_lens.fill_(5)
    static.context_lens.fill_(4)
    static.slot_mapping.fill_(24)
    following = GraphDecodeBatch(101, 29, 4, 5, 4, 24, (3, 6), (101,))
    static.load_graph_batch(following, initialize_state=False, block_size=4)
    assert static.input_ids.item() == 29
    assert static.positions.item() == 4
    assert static.seq_lens.item() == 5
    assert static.context_lens.item() == 4
    assert static.slot_mapping.item() == 24
    assert static.block_table.tolist() == [[3, 6, -1, -1]]
    assert pointers == tuple(t.data_ptr() for t in (
        static.input_ids, static.positions, static.seq_lens,
        static.context_lens, static.slot_mapping, static.block_table,
    ))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Async D2H readback requires CUDA")
def test_pinned_async_token_readback_roundtrip(tiny_config):
    from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
    from mini_llm.attention.naive import NaivePagedAttentionBackend
    from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
    model = Qwen35ForCausalLM(tiny_config, NaivePagedAttentionBackend(), gdn_backend="reference")
    engine = assemble_hybrid_engine(model, tiny_config, device="cuda", dtype=torch.float32,
                                    block_size=4, num_blocks=16, max_num_seqs=1,
                                    max_num_batched_tokens=16)
    runner = engine.model_runner
    source = torch.tensor([12345], device="cuda", dtype=torch.long)
    runner.enqueue_graph_token_readback(source)
    assert runner._token_readback_host.is_pinned()
    assert runner.wait_graph_token_readback() == [12345]
    assert not runner._token_readback_pending


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cross-request CUDA Graph requires GPU")
@torch.inference_mode()
@pytest.mark.parametrize("window", [1, 2])
def test_graph_reuse_keeps_requests_isolated(tiny_config, window):
    from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
    from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
    from mini_llm.engine.sequence import Sequence
    from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
    from mini_llm.sampling_params import SamplingParams

    def make_engine(reuse):
        torch.manual_seed(214)
        model = Qwen35ForCausalLM(tiny_config, GraphPagedAttentionBackend(), gdn_backend="reference")
        engine = assemble_hybrid_engine(model, tiny_config, device="cuda", dtype=torch.float32,
                                        block_size=4, num_blocks=16, max_num_seqs=1)
        engine.model_runner.enable_decode_graph(max_blocks=4, warmup_steps=1, max_window_steps=window, reuse=reuse)
        return engine

    base, reuse = make_engine(False), make_engine(True)
    runner = reuse.model_runner
    sample = SamplingParams(temperature=0)

    def tokens(engine, seq_id, ids, stop=()):
        seq = Sequence(seq_id, "reuse test", ids, max_new_tokens=5, stop_token_ids=stop)
        engine.add_request(seq)
        while not seq.is_finished:
            if window > 1:
                engine.step_decode_window(sample, max_steps=window)
            else:
                engine.step(sample)
        assert not (seq.block_table or engine.model_runner._graph_sessions
                    or engine.model_runner.gdn_states.seq_to_slot
                    or engine.scheduler.block_manager.used_block_ids)
        return seq.output_token_ids

    for offset, ids in enumerate(([2, 5, 7], [11, 13, 17, 19, 21], [3, 6])):
        assert tokens(base, 500+offset, ids) == tokens(reuse, 600+offset, ids)
    assert runner.decode_graph_stats["captures"] == 1
    assert runner.decode_graph_stats["reuses"] == 2
    old = runner._idle_graph_session
    runner.check_finite = True
    assert tokens(base, 520, [2,5,7]) == tokens(reuse, 620, [2,5,7])
    assert old.closed and runner.decode_graph_stats["captures"] == 2
    last = runner._idle_graph_session
    runner.enable_decode_graph(max_blocks=4,warmup_steps=1,max_window_steps=window,reuse=True)
    assert last.closed and runner._idle_graph_session is None
    expected = tokens(base, 521, [3,6])
    side = torch.cuda.Stream()
    assert tokens(reuse, 621, [3,6]) == expected
    assert runner.decode_graph_stats["captures"] == 3
    last = runner._idle_graph_session
    with torch.cuda.stream(side):
        assert tokens(reuse, 622, [3,6]) == expected
        assert old.closed and last.closed and runner.decode_graph_stats["captures"] == 4
        assert tokens(reuse, 623, [3,6]) == expected
    assert runner.decode_graph_stats["reuses"] == 3
    runner.clear_decode_graph_cache()
    assert runner._idle_graph_session is None
