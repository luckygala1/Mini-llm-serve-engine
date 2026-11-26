"""Aggregate measured graph kernel events from an Nsight Systems SQLite export."""
import collections
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
launches = dict(db.execute("""select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME r
    join StringIds s on s.id=r.nameId where s.value like '%GraphLaunch%'"""))
assert len(launches) == 32
by_launch = collections.defaultdict(list)
for cid, *row in db.execute("""select correlationId,start,end,graphNodeId,s.value,gridX
    from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName
    where graphNodeId > 0 order by start"""):
    by_launch[cid].append(row)
assert by_launch.keys() == launches.keys()
baseline = None
spans = []
calls = []
for cid in sorted(launches, key=launches.get):
    rows = by_launch[cid]
    signature = {(node, symbol, grid) for _, _, node, symbol, grid in rows}
    if baseline is None:
        baseline = signature
    assert signature == baseline and len(rows) == len(signature)
    spans.append((max(r[1] for r in rows)-rows[0][0])/1e6)
    groups = collections.defaultdict(list)
    for start, end, _, symbol, grid in rows:
        if 'int4_gemv' in symbol:
            groups[symbol, grid].append((end-start)/1e6)
    assert sum(map(len, groups.values())) == 401
    calls.append(groups)
report = dict(replays=len(spans), graph_kernel_nodes=len(baseline), span_ms=spans,
              mean_span_ms=statistics.mean(spans), groups=[])
for symbol, grid in calls[0]:
    samples = [sum(g[symbol, grid]) for g in calls]
    counts = [len(g[symbol, grid]) for g in calls]
    assert len(set(counts)) == 1
    report['groups'].append(dict(symbol=symbol, grid_x=grid, calls_per_step=counts[0],
        ms_per_replay=samples, mean_ms=statistics.mean(samples)))
report['groups'].sort(key=lambda x: -x['mean_ms'])
print(json.dumps(report, indent=2))
