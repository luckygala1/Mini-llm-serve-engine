"""Check changing physical pages under Graph Replay and pair Attention microtimings."""
import json
from pathlib import Path
from statistics import median

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.attention.metadata import AttentionMetadata
from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import KVCacheConfig, KVCacheManager
from mini_llm.attention.fused_gather import FusedGatherAttention


@torch.inference_mode()
def run():
    torch.manual_seed(20261128)
    h, kv, d, page = 24, 4, 256, 16
    cases = {}
    for cap, lengths in ((24, (1, 193, 367)), (144, (32, 2079, 2201))):
        config = KVCacheConfig(1, cap+3, page, kv, d, torch.bfloat16, "cuda")
        stores = [KVCacheManager(config, BlockManager(cap+3,page)) for _ in range(2)]
        q = torch.randn(1,h,d,device="cuda",dtype=torch.bfloat16)
        k = torch.randn(1,kv,d,device="cuda",dtype=torch.bfloat16)
        v = torch.randn_like(k)
        table = torch.full((1,cap),-1,device="cuda",dtype=torch.int32)
        length = torch.ones(1,device="cuda",dtype=torch.int32)
        slot = torch.zeros(1,device="cuda",dtype=torch.int64)
        metadata = AttentionMetadata(seq_ids=[0], query_start_loc=torch.tensor([0,1],device="cuda"),
            seq_lens=length, context_lens=length, block_table=table, slot_mapping=slot,
            positions=slot, is_prefill=[False])
        backends = (GraphPagedAttentionBackend(), FusedGatherAttention())
        pairs = list(zip(backends,stores))
        original_k = torch.randn_like(stores[0].k_cache)
        original_v = torch.randn_like(stores[0].v_cache)

        def update(seq_len):
            order = torch.randperm(cap+3,device="cuda")[: (seq_len+page-1)//page]
            table.fill_(-1)
            table[0,:len(order)].copy_(order)
            lengths = torch.arange(page,device="cuda")[None,:] + page*torch.arange(len(order),device="cuda")[:,None]
            valid = lengths < seq_len
            length.fill_(seq_len)
            slot.copy_((order[-1]*page+(seq_len-1)%page).reshape(1))
            for store in stores:
                for target, source in ((store.k_cache,original_k),(store.v_cache,original_v)):
                    target.fill_(float("nan"))
                    target[0].index_copy_(0, order, source[0].index_select(0,order)
                                          .masked_fill(~valid[:,:,None,None],float("nan")))
            q.normal_()
            k.normal_()
            v.normal_()

        update(lengths[0])
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for backend, store in pairs:
                for _ in range(3):
                    backend.forward(q,k,v,0,metadata,store)
        torch.cuda.current_stream().wait_stream(side)
        graphs, outputs = [], []
        for backend, store in pairs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = backend.forward(q,k,v,0,metadata,store)
            graphs.append(graph)
            outputs.append(result)
        pointers = [out.data_ptr() for out in outputs]
        correctness = []
        for seq_len in lengths:
            update(seq_len)
            for graph in graphs:
                graph.replay()
            assert pointers == [out.data_ptr() for out in outputs]
            assert all(torch.isfinite(x).all() for x in outputs)
            a,b = [x.float() for x in outputs]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            for left,right in ((stores[0].k_cache,stores[1].k_cache),(stores[0].v_cache,stores[1].v_cache)):
                torch.testing.assert_close(left,right,rtol=0,atol=0,equal_nan=True)
            correctness.append(dict(length=seq_len,max_abs=(a-b).abs().max().item(),
                relative_l2=((a-b).norm()/a.norm()).item()))
        timings = [[],[]]
        for index in range(10):
            for arm in ((1,0) if index%2 else (0,1)):
                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(100):
                    graphs[arm].replay()
                end.record()
                end.synchronize()
                timings[arm].append(start.elapsed_time(end)*10)
        drops = [100*(1-b/a) for a,b in zip(*timings)]
        cases[cap] = dict(correctness=correctness,timed_length=lengths[-1],samples_us=timings,
            baseline_us=median(timings[0]),candidate_us=median(timings[1]),
            median_paired_drop_pct=median(drops), wins=sum(x>0 for x in drops))
    Path("gather_micro.json").write_text(json.dumps(cases,indent=2)+"\n")


if __name__ == "__main__":
    run()
