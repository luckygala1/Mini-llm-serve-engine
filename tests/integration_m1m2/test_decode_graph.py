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
    graphed.model_runner.enable_decode_graph(max_blocks=4, warmup_steps=2)
    generated = []
    graph_sampler_calls = {"count": 0}
    original_graph_sampler = graphed.sampler.sample
    def count_graph_sampler(logits, params):
        graph_sampler_calls["count"] += 1
        return original_graph_sampler(logits, params)
    graphed.sampler.sample = count_graph_sampler
    for engine in (eager, graphed):
        req = Sequence(101, "test", [2, 5, 7, 3, 11], max_new_tokens=4)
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
