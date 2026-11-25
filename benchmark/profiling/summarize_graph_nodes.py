"""Attribute graph kernel durations by CUDA symbol and launch geometry."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def summarize(db_path):
    db = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    launches = dict(db.execute("""select r.correlationId,r.start from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds s on s.id=r.nameId where s.value like '%GraphLaunch%'"""))
    assert len(launches) == 32
    records = defaultdict(list)
    for cid, start, end, node, symbol, gx, gy, gz, bx, by, bz in db.execute("""
        select k.correlationId,k.start,k.end,k.graphNodeId,s.value,
               k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
        where k.graphNodeId is not null order by k.start"""):
        records[cid].append((start, end, node, symbol, (gx, gy, gz), (bx, by, bz)))
    assert set(records) == set(launches)
    signature = None
    durations = defaultdict(list)
    spans = []
    for cid in sorted(records, key=launches.get):
        rows = records[cid]
        sig = Counter((node, symbol, grid, block) for _, _, node, symbol, grid, block in rows)
        if signature is None:
            signature = sig
        assert sig == signature
        spans.append((max(row[1] for row in rows) - rows[0][0]) / 1e6)
        times = Counter()
        counts = Counter()
        for start, end, _, symbol, grid, block in rows:
            key = (symbol, grid, block)
            times[key] += end - start
            counts[key] += 1
        for key, total in times.items():
            durations[key].append(total / 1e6)
    groups = [dict(symbol=s, grid=g, block=b, count=counts[s,g,b], mean_ms=statistics.mean(v),
                   ms_by_replay=v) for (s,g,b),v in durations.items()]
    groups.sort(key=lambda r: -r['mean_ms'])
    assert sum(r['count'] for r in groups if 'int4_gemv_group128_kernel' in r['symbol']) == 400
    assert sum(r['count'] for r in groups if 'int4_gemv_warp_reduce_kernel' in r['symbol']) == 1
    return dict(replays=len(records), kernels_per_replay=sum(counts.values()),
                kernel_span_ms=spans, groups=groups)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("database", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        json.dump(summarize(args.database), f, indent=2)
