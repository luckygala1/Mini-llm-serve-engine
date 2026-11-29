"""Isolate QKV preparation from the actual short Decode graph timeline."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def load_replays(path):
    events = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        for graph, stream, start, end, symbol, full in db.execute("""
            SELECT k.correlationId,k.streamId,k.start,k.end,s.value,l.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds l ON l.id=k.demangledName
            WHERE k.graphNodeId>0 ORDER BY k.start
        """):
            events[graph][stream].append((start, end, symbol, full))
        launches, = db.execute("""
            SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
        """).fetchone()
    assert launches == len(events) == 32
    return events


def durations(nodes):
    return sum(b - a for a, b, _, _ in nodes) / 1e6


def one_step(by_stream):
    prep, gate, all_nodes = [], [], []
    anchors = 0
    for stream in by_stream.values():
        all_nodes.extend(stream)
        previous_proj = None
        for i, (_, _, symbol, _) in enumerate(stream):
            if symbol == "int4_gemv_group128_kernel":
                previous_proj = i
            if symbol != "gather_kv":
                continue
            anchors += 1
            assert previous_proj is not None and previous_proj < i - 2
            assert all("index_copy_kernel_impl" in row[3] for row in stream[i-2:i])
            assert stream[i+1][2] == "fmha_cutlassF_bf16_aligned_32x128_gmem_sm80"
            out_proj = next(j for j in range(i+2, len(stream)) if stream[j][2] == "int4_gemv_group128_kernel")
            prep.extend(stream[previous_proj+1:i-2])
            gate.extend(stream[i+2:out_proj])
    assert anchors == 16
    active, end = 0, 0
    for a, b, _, _ in sorted(all_nodes):
        active += max(0, b - max(a, end))
        end = max(b, end)
    span = end - min(a for a, _, _, _ in all_nodes)
    return dict(prep_nodes=len(prep), prep_ms=durations(prep), gate_nodes=len(gate), gate_ms=durations(gate),
                graph_nodes=len(all_nodes), graph_span_ms=span / 1e6, busy_ms=active / 1e6,
                graph_gap_ms=(span-active)/1e6, prep_symbols=dict(Counter(k[2] for k in prep)))


def analyze(path):
    steps = [one_step(x) for x in load_replays(path).values()]
    arm = "candidate" if all(x["prep_symbols"].get("_prepare") == 16 for x in steps) else "control"
    if arm == "control":
        assert all(x["prep_nodes"] == 528 and "_prepare" not in x["prep_symbols"] for x in steps)
    count = {k: sorted({row[k] for row in steps}) for k in ("prep_nodes", "gate_nodes", "graph_nodes")}
    times = {k: fmean(row[k] for row in steps) for k in ("prep_ms", "gate_ms", "busy_ms")}
    times.update({k: median(row[k] for row in steps) for k in ("graph_span_ms", "graph_gap_ms")})
    return arm, dict(file=path.name, replays=len(steps), counts=count, times_ms=times, steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="+")
    args = parser.parse_args()
    rows = dict(analyze(p) for p in args.sqlite)
    assert len(rows) == len(args.sqlite)
    print(json.dumps(rows, indent=2, allow_nan=False))
