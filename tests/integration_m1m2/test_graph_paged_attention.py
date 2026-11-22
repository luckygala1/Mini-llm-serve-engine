"""Focused reference correctness and isolated CUDA Graph replay checks.

No full-27B load, no Nsight, no perf assertions. GPU capture test skips on CPU.
"""
import pytest
import torch

from mini_llm.attention.metadata import AttentionMetadata
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.prepared_batch import PreparedBatch
from mini_llm.engine.cuda_graph_inputs import StaticDecodeInputs
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheConfig, KVCacheManager


BLOCK_SIZE = 4
PHYSICAL = (3, 6)


def make_cache(device, dtype):
    manager = BlockManager(8, BLOCK_SIZE, enable_prefix_cache=False)
    cache = KVCacheManager(KVCacheConfig(
        num_layers=1, num_blocks=8, block_size=BLOCK_SIZE,
        num_kv_heads=2, head_dim=8, dtype=dtype, device=str(device)), manager)
    cache.k_cache.zero_()
    cache.v_cache.zero_()
    return cache


def make_batch(device, *, token=11, position=0, physical=PHYSICAL,
               seq_len=1, pad=False):
    n_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    blocks = list(physical[:n_blocks])
    if pad:
        blocks.extend([-1] * (4 - len(blocks)))
    last = physical[(seq_len - 1) // BLOCK_SIZE] * BLOCK_SIZE + (seq_len - 1) % BLOCK_SIZE
    m = AttentionMetadata(
        seq_ids=[101], query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
        seq_lens=torch.tensor([seq_len], device=device, dtype=torch.int32),
        context_lens=torch.tensor([seq_len - 1], device=device, dtype=torch.int32),
        block_table=torch.tensor([blocks], device=device, dtype=torch.int32),
        slot_mapping=torch.tensor([last], device=device, dtype=torch.long),
        positions=torch.tensor([position], device=device, dtype=torch.long),
        is_prefill=[False],
    )
    return PreparedBatch(
        input_ids=torch.tensor([token], device=device, dtype=torch.long),
        positions=m.positions, attention_metadata=m,
        logits_indices=torch.tensor([0], device=device, dtype=torch.long),
        sample_seq_ids=[101],
    )


def seed_cache(cache, seq_len, device, dtype):
    """Fill the already-computed logical prefix in the correct physical pages."""
    torch.manual_seed(2701 + seq_len)
    for i in range(seq_len - 1):
        block, offset = PHYSICAL[i // BLOCK_SIZE], i % BLOCK_SIZE
        cache.k_cache[0, block, offset] = torch.randn(2, 8, device=device, dtype=dtype)
        cache.v_cache[0, block, offset] = torch.randn(2, 8, device=device, dtype=dtype)
    # Poison *unused* physical storage to catch unmasked invalid pages.
    cache.k_cache[0, 0].fill_(float('nan'))
    cache.v_cache[0, 0].fill_(float('nan'))


@pytest.mark.parametrize('seq_len', [1, 3, 4, 5, 8])
def test_graph_paged_matches_naive_cpu(seq_len):
    device, dtype = 'cpu', torch.float32
    c, reference = make_cache(device, dtype), make_cache(device, dtype)
    seed_cache(c, seq_len, device, dtype)
    reference.k_cache.copy_(c.k_cache)
    reference.v_cache.copy_(c.v_cache)
    torch.manual_seed(99 + seq_len)
    q = torch.randn(1, 4, 8)
    k = torch.randn(1, 2, 8)
    v = torch.randn(1, 2, 8)
    a = make_batch(device, position=seq_len - 1, seq_len=seq_len, pad=True)
    b = make_batch(device, position=seq_len - 1, seq_len=seq_len, pad=False)
    actual = GraphPagedAttentionBackend().forward(q, k, v, 0, a.attention_metadata, c)
    expected = NaivePagedAttentionBackend().forward(q, k, v, 0, b.attention_metadata, reference)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    # The new K/V were written at the same physical slot in both caches.
    torch.testing.assert_close(c.k_cache, reference.k_cache, equal_nan=True)
    torch.testing.assert_close(c.v_cache, reference.v_cache, equal_nan=True)


def test_prefill_falls_back_to_existing_reference():
    device, dtype = 'cpu', torch.float32
    cache, ref = make_cache(device, dtype), make_cache(device, dtype)
    m = make_batch(device, seq_len=2, pad=False).attention_metadata
    m.is_prefill = [True]
    m.query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
    m.slot_mapping = torch.tensor([3 * BLOCK_SIZE, 3 * BLOCK_SIZE + 1], dtype=torch.long)
    m.positions = torch.tensor([0, 1], dtype=torch.long)
    torch.manual_seed(12)
    q = torch.randn(2, 4, 8)
    k = torch.randn(2, 2, 8)
    v = torch.randn(2, 2, 8)
    actual = GraphPagedAttentionBackend().forward(q, k, v, 0, m, cache)
    expected = NaivePagedAttentionBackend().forward(q, k, v, 0, m, ref)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_static_input_load_keeps_metadata_addresses_and_rejects_overflow():
    s = StaticDecodeInputs(101, 4, device='cpu')
    ptrs = [t.data_ptr() for t in (
        s.input_ids, s.positions, s.slot_mapping, s.seq_lens,
        s.context_lens, s.block_table, s.query_start_loc)]
    for seq_len in (1, 5):
        batch = make_batch('cpu', token=12 + seq_len, position=seq_len - 1,
                           seq_len=seq_len, pad=False)
        s.load(batch)
        assert s.metadata.block_table is s.block_table
        assert s.metadata.positions is s.positions
        assert s.block_table.tolist() == [[3, 6 if seq_len > 4 else -1, -1, -1]]
    assert [t.data_ptr() for t in (
        s.input_ids, s.positions, s.slot_mapping, s.seq_lens,
        s.context_lens, s.block_table, s.query_start_loc)] == ptrs
    large = make_batch('cpu', seq_len=5)
    large.attention_metadata.block_table = torch.tensor([[3, 6, 2, 4, 0]], dtype=torch.int32)
    before = s.input_ids.clone()
    with pytest.raises(RuntimeError, match='bucket'):
        s.load(large)
    torch.testing.assert_close(s.input_ids, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='RTX CUDA Graph test requires GPU')
def test_isolated_decode_attention_capture_replays_with_new_blocks_and_length():
    device, dtype = 'cuda', torch.bfloat16
    backend = GraphPagedAttentionBackend()
    cache, reference = make_cache(device, dtype), make_cache(device, dtype)
    static = StaticDecodeInputs(101, 4, device=device)
    q = torch.empty(1, 4, 8, dtype=dtype, device=device)
    k = torch.empty(1, 2, 8, dtype=dtype, device=device)
    v = torch.empty(1, 2, 8, dtype=dtype, device=device)
    static.load(make_batch(device, seq_len=1, pad=False))
    q.fill_(0.25); k.fill_(0.5); v.fill_(1)

    # Warm up on the side stream before capture, then reset mutable KV data.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            backend.forward(q, k, v, 0, static.metadata, cache)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    cache.k_cache.zero_(); cache.v_cache.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = backend.forward(q, k, v, 0, static.metadata, cache)
    output_address = output.data_ptr()

    for seq_len in (1, 5):
        cache.k_cache.zero_(); cache.v_cache.zero_()
        reference.k_cache.zero_(); reference.v_cache.zero_()
        seed_cache(cache, seq_len, device, dtype)
        reference.k_cache.copy_(cache.k_cache)
        reference.v_cache.copy_(cache.v_cache)
        torch.manual_seed(seq_len + 111)
        next_q = torch.randn(1, 4, 8, device=device, dtype=dtype)
        next_k = torch.randn(1, 2, 8, device=device, dtype=dtype)
        next_v = torch.randn(1, 2, 8, device=device, dtype=dtype)
        q.copy_(next_q); k.copy_(next_k); v.copy_(next_v)
        regular = make_batch(device, token=seq_len + 20,
                             position=seq_len - 1, seq_len=seq_len, pad=False)
        static.load(regular)
        graph.replay()
        torch.cuda.synchronize()
        recorded = output.clone()
        expected = NaivePagedAttentionBackend().forward(
            next_q, next_k, next_v, 0, regular.attention_metadata, reference)
        assert output.data_ptr() == output_address
        assert torch.isfinite(recorded).all()
        torch.testing.assert_close(recorded, expected, rtol=0.04, atol=0.04)


def test_static_input_load_can_preserve_graph_feedback_token():
    static = StaticDecodeInputs(101, 4, device="cpu")
    first = make_batch("cpu", token=17, position=0, seq_len=1)
    static.load(first)
    input_ptr = static.input_ids.data_ptr()
    static.input_ids.fill_(29)  # Simulate a token written by the captured Graph.

    following = make_batch("cpu", token=31, position=1, seq_len=2)
    static.load(following, copy_input_ids=False)

    assert static.input_ids.item() == 29
    assert static.input_ids.data_ptr() == input_ptr
    assert static.positions.item() == 1
    assert static.seq_lens.item() == 2
    assert static.slot_mapping.item() == following.attention_metadata.slot_mapping.item()
