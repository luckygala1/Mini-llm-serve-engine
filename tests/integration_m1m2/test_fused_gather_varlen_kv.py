"""GPU replay under changed physical pages and valid lengths around key tiles."""
import pytest
import torch

from mini_llm.attention.metadata import AttentionMetadata
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheConfig, KVCacheManager


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="Compact KV Graph Replay is verified on SM120")
@pytest.mark.parametrize(("bucket", "paged_k8"), ((24, False), (144, False), (144, True)))
def test_sentinel_matches_fixed_bucket_after_replacing_physical_pages(bucket, paged_k8):
    pytest.importorskip("triton")
    if paged_k8:
        pytest.importorskip("mini_llm.ops._paged_attention_k8")
    from mini_llm.attention.fused_gather import FusedGatherAttention

    device, dtype = "cuda", torch.bfloat16
    page, blocks, kv_heads, dim = 16, bucket, 4, 256
    config = KVCacheConfig(1, blocks, page, kv_heads, dim, dtype, device)
    stores = [KVCacheManager(config, BlockManager(blocks, page)) for _ in range(2)]

    def tensor(data, dtype):
        return torch.tensor(data, dtype=dtype, device=device)

    table = tensor([[5] + [-1] * (bucket - 1)], torch.int32)
    length = tensor([1], torch.int32)
    slot = tensor([5 * page], torch.long)
    meta = AttentionMetadata([0], tensor([0, 1], torch.int32), length, length - 1,
                             table, slot, length.long() - 1, [False])
    rng = torch.Generator(device=device).manual_seed(7717)
    q = torch.randn((1, 24, dim * 2), generator=rng, dtype=dtype, device=device)[..., :dim]
    k = torch.randn((1, kv_heads, dim), generator=rng, dtype=dtype, device=device)
    v = torch.randn((1, kv_heads, dim), generator=rng, dtype=dtype, device=device)
    source = [torch.randn(x.shape, generator=rng, dtype=dtype, device=device)
              for x in (stores[0].k_cache, stores[0].v_cache)]
    for store in stores:
        store.k_cache.copy_(source[0])
        store.v_cache.copy_(source[1])

    backends = [
        FusedGatherAttention(compact_kv=True, split_attention_v=paged_k8),
        FusedGatherAttention(compact_kv=True, varlen_kv=True, paged_k8=paged_k8),
    ]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for backend, store in zip(backends, stores, strict=True):
            backend.forward(q, k, v, 0, meta, store)
    torch.cuda.current_stream().wait_stream(side)

    replays, outputs = [], []
    for backend, store in zip(backends, stores, strict=True):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = backend.forward(q, k, v, 0, meta, store)
        replays.append(graph)
        outputs.append(output)
    pointers = [output.data_ptr() for output in outputs]

    lengths = [1,16,17,127,128,129,255,256,257]
    lengths += [2048, 2049, 2176, 2177, 2178, 2179] if bucket == 144 else []
    for tokens in (*lengths, bucket * page - 1, bucket * page):
        page_count = (tokens + page - 1) // page
        ids = torch.randperm(blocks, generator=rng, device=device)[:page_count]
        physical = ids.tolist()
        table.fill_(-1)
        table[0, :len(physical)].copy_(ids)
        length.fill_(tokens)
        slot.fill_(physical[-1] * page + (tokens - 1) % page)
        q.normal_(generator=rng)
        k.normal_(generator=rng)
        v.normal_(generator=rng)
        valid = torch.arange(len(physical) * page, device=device).reshape(-1, page) < tokens
        for store in stores:
            for ref, cache in zip(source, (store.k_cache, store.v_cache), strict=True):
                cache.fill_(float("nan"))
                cache[0].index_copy_(0, ids, ref[0, ids].masked_fill(~valid[..., None, None], float("nan")))
        for graph in replays:
            graph.replay()

        assert [output.data_ptr() for output in outputs] == pointers
        assert torch.isfinite(outputs[0]).all()
        assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16)), (
            bucket,tokens,int((outputs[0].view(torch.int16)!=outputs[1].view(torch.int16)).sum())
        )
        for index, current in enumerate((k, v)):
            left, right = [store.get_layer_cache(0)[index] for store in stores]
            assert torch.equal(left.flatten(0, 1).index_select(0, slot), current)
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
