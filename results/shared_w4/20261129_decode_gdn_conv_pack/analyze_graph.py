"""Verify GDN projection layout kernels in a pair of real-model Graph traces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def categorize(symbol, full):
    if symbol == "_update":
        return "conv"
    if symbol == "_conv_pack":
        return "conv_pack"
    if "bfloat16_copy_kernel_cuda" in full:
        return "cast"
    if "direct_copy_kernel_cuda" in full:
        return "copy"
    return None


def read(path):
    replays = defaultdict(list)
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        for row in db.execute("""
            SELECT k.correlationId,k.streamId,k.start,k.end,s.value,f.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds f ON f.id=k.demangledName
            WHERE k.graphNodeId>0 ORDER BY k.start
        """):
            replay, *kernel = row
            replays[replay].append(kernel)
        launches, = db.execute("""
            SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
        """).fetchone()
    assert len(replays) == launches == 32
    return replays


def analyze(path):
    replays = read(path)
    observed = set()
    rows = []
    for kernels in replays.values():
        ids = {sid for sid, _, _, symbol, _ in kernels if symbol in ("_update", "_conv_pack")}
        assert len(ids) == 1
        counts, times = Counter(), Counter()
        for sid, start, end, symbol, full in kernels:
            category = categorize(symbol, full) if sid in ids else None
            if category:
                counts[category] += 1
                times[category] += (end - start) / 1.e6
        if counts["conv_pack"]:
            assert counts["conv_pack"] == 48 and counts["conv"] == 0
            label = "packed"
        else:
            assert counts["conv"] == 48 and counts["conv_pack"] == 0
            label = "control"
        observed.add(label)
        a, b = kernels[0][1], max(k[2] for k in kernels)
        active, previous = 0, a
        for _, start, end, _, _ in kernels:
            active += max(0, end - max(start, previous))
            previous = max(previous, end)
        rows.append(dict(node_count=len(kernels), qkv_stream=next(iter(ids)),
                         span_ms=(b-a)/1.e6, busy_ms=active/1.e6,
                         gap_ms=(b-a-active)/1.e6, counts=dict(counts), times_ms=dict(times)))
    label, = observed
    categories = ("conv", "cast", "copy", "conv_pack")
    counts = {name: sorted({r["counts"].get(name, 0) for r in rows}) for name in categories}
    means = {name: fmean(r["times_ms"].get(name, 0.0) for r in rows) for name in categories}
    return label, dict(file=path.name, replays=len(rows),
                       graph_nodes_per_decode=sorted({r["node_count"] for r in rows}),
                       qkv_stream_node_counts_per_decode=counts, qkv_stream_mean_ms_per_decode=means,
                       layout_phase_ms=sum(means.values()), span_median_ms=median(r["span_ms"] for r in rows),
                       busy_mean_ms=fmean(r["busy_ms"] for r in rows),
                       gap_median_ms=median(r["gap_ms"] for r in rows), replay_rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs=2, type=Path)
    args = parser.parse_args()
    results = dict(analyze(path) for path in args.traces)
    assert set(results) == {"control", "packed"}
    print(json.dumps(results, indent=2, allow_nan=False))
