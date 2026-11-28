"""Summarize graph-only kernel elapsed time and GPU busy time per replay."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def analyze(path):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as sql:
        launches = dict(sql.execute("""
            select r.correlationId,r.start from CUPTI_ACTIVITY_KIND_RUNTIME r
            join StringIds s on s.id=r.nameId where s.value like '%GraphLaunch%'
        """))
        assert len(launches) == 32
        rows = defaultdict(list)
        for cid, begin, end, node, name, short, gx,gy,gz, bx,by,bz in sql.execute("""
            select k.correlationId,k.start,k.end,k.graphNodeId,s.value,t.value,
                   k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id
            join StringIds t on k.shortName=t.id where k.graphNodeId > 0 order by k.start
        """):
            rows[cid].append((begin,end,node,name,short,(gx,gy,gz),(bx,by,bz)))
    assert rows.keys() == launches.keys()
    signature = None
    samples = defaultdict(list)
    spans, unions, gaps = [], [], []
    for cid in sorted(rows, key=launches.__getitem__):
        replay = rows[cid]
        ids = Counter((node, name, grid, block) for _,_,node,name,_,grid,block in replay)
        if signature is None:
            signature = ids
        assert ids == signature
        prev = union = 0
        times, counts = Counter(), Counter()
        for begin, end, _, name, short, grid, block in replay:
            union += max(0, end-max(prev,begin))
            prev = max(prev,end)
            key = name,short,grid,block
            times[key] += end-begin
            counts[key] += 1
        span = prev-replay[0][0]
        unions.append(union/1e6)
        spans.append(span/1e6)
        gaps.append((span-union)/1e6)
        for key,value in times.items():
            samples[key].append(value/1e6)
    groups = [dict(kernel=name, symbol=short, grid=grid, block=block, count=counts[key],
                   mean_ms=fmean(values), ms_by_replay=values)
              for key,values in samples.items() for name,short,grid,block in (key,)]
    groups.sort(key=lambda item: -item["mean_ms"])
    return dict(replays=len(rows), kernels_per_replay=sum(counts.values()),
        gpu_kernel_span_median_ms=median(spans), gpu_busy_union_median_ms=median(unions),
        gpu_internal_gap_median_ms=median(gaps), spans_ms=spans, unions_ms=unions, gaps_ms=gaps,
        groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.database), indent=2))
