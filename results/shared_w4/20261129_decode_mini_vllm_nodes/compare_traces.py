"""Compare matched steady CUDA Graph nodes and kernels outside the Graph."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


def analyze(database, nodes, attention_symbols, gather_symbols):
    n=nodes["replays"]
    assert n==32
    observed=[]
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as conn:
        observed.extend(conn.execute("""
            select k.start,k.end,coalesce(k.graphNodeId,0),s.value,t.value,k.gridX,k.gridY,k.gridZ,
                   k.blockX,k.blockY,k.blockZ,k.deviceId,k.contextId
            from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on s.id=k.demangledName join StringIds t on t.id=k.shortName
            order by k.start
        """))
    assert len({(r[-2],r[-1]) for r in observed})==1
    groups=defaultdict(Counter)
    n_graph=n_other=0
    graph_time=outside_time=busy=prev=0
    for start,end,node,kernel,symbol,gx,gy,gz,bx,by,bz,_,_ in observed:
        elapsed=end-start
        assert elapsed>=0
        busy+=max(0,end-max(start,prev))
        prev=max(prev,end)
        if node:
            n_graph+=1
            graph_time+=elapsed
        else:
            n_other+=1
            outside_time+=elapsed
            groups[(kernel,symbol,(gx,gy,gz),(bx,by,bz))].update(count=1,kernel_ns=elapsed)
    assert n_graph == nodes["kernels_per_replay"] * n
    scale=n*1e6
    outside=sorted((dict(kernel=k,symbol=s,grid=g,block=b,count_total=v["count"],
                         gpu_ms_per_decode=v["kernel_ns"]/scale)
                    for (k,s,g,b),v in groups.items()),key=lambda x:-x["gpu_ms_per_decode"])
    measure=lambda symbols:sum(g["mean_ms"] for g in nodes["groups"] if g["symbol"] in symbols)
    observed_symbols={g["symbol"] for g in nodes["groups"]}
    assert set(attention_symbols) <= observed_symbols and set(gather_symbols) <= observed_symbols
    return dict(replays=n, graph_kernels_total=n_graph, outside_kernels_total=n_other,
                graph_kernel_cumulative_ms_per_decode=graph_time/scale,
                outside_kernel_cumulative_ms_per_decode=outside_time/scale,
                all_kernel_cumulative_ms_per_decode=(graph_time+outside_time)/scale,
                all_kernel_busy_union_ms_per_decode=busy/scale,
                graph_kernel_span_median_ms=nodes["gpu_kernel_span_median_ms"],
                attention_core_gpu_ms_per_decode=measure(attention_symbols),
                selected_kv_gpu_ms_per_decode=measure(gather_symbols),
                attention_symbols=attention_symbols, selected_kv_symbols=gather_symbols,
                outside_graph=outside)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("mini_sqlite","mini_nodes","vllm_sqlite","vllm_nodes"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    read=lambda f:json.loads(f.read_text())
    mini=analyze(args.mini_sqlite,read(args.mini_nodes),
        ["fmha_cutlassF_bf16_aligned_32x128_gmem_sm80"],["gather_kv"])
    vllm=analyze(args.vllm_sqlite,read(args.vllm_nodes),
        ["flash_fwd_splitkv_kernel","flash_fwd_splitkv_combine_kernel"],["reshape_and_cache_flash_kernel"])
    print(json.dumps(dict(mini=mini,vllm=vllm),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
