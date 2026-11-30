"""Measure Paged K8 tile merge and its output gate from Graph node timestamps."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def analyze(path):
    launches = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for corr, stream, start, end, name, symbol in db.execute("""
            SELECT k.correlationId, k.streamId, k.start, k.end, s.value, f.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            JOIN StringIds f ON f.id = k.demangledName
            WHERE k.graphNodeId > 0 ORDER BY k.start
        """):
            launches[corr][stream].append((start, end, name, symbol))
    runs = []
    for streams in launches.values():
        kernels = [node for nodes in streams.values() for node in nodes]
        merges, gates = [], []
        for nodes in streams.values():
            for i, row in enumerate(nodes):
                if row[2] != "merge_tiles":
                    continue
                merges.append(row)
                projection = next(j for j in range(i+1, i+5) if nodes[j][2] == "int4_gemv_group128_kernel")
                gate_nodes = [node for node in nodes[i+1:projection]
                              if "sigmoid_kernel_cuda" in node[3] or "MulFunctor<float>" in node[3]]
                if gate_nodes:
                    assert len(gate_nodes) == 2
                    assert "sigmoid_kernel_cuda" in gate_nodes[0][3] and "MulFunctor<float>" in gate_nodes[1][3]
                    gates.extend(gate_nodes)
        assert len(merges) == 16 and len(gates) in (0, 32)
        span = max(b for _, b, _, _ in kernels) - min(a for a, _, _, _ in kernels)
        runs.append(dict(merge_ns=sum(b-a for a,b,*_ in merges), gates_ns=sum(b-a for a,b,*_ in gates),
                         graph_kernel_nodes=len(kernels), gate_nodes=len(gates), span_ns=span))
    assert len(runs) == 32
    return dict(sqlite_sha256=sha256(path.read_bytes()).hexdigest(),
                merge_mean_us=fmean(r["merge_ns"] for r in runs)/1000,
                output_gate_mean_us=fmean(r["gates_ns"] for r in runs)/1000,
                graph_nodes=sorted({r["graph_kernel_nodes"] for r in runs}),
                output_gate_nodes=sorted({r["gate_nodes"] for r in runs}),
                span_median_ms=median(r["span_ns"] for r in runs)/1e6, replays=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.sqlite), indent=2, allow_nan=False))
