"""Attribute residual chains and full Replay time on the GPU node timeline."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def replays(path):
    result = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        for replay, stream, start, end, name, full in db.execute("""
            SELECT k.correlationId,k.streamId,k.start,k.end,s.value,d.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds d ON d.id=k.demangledName WHERE k.graphNodeId>0 ORDER BY start
        """):
            result[replay][stream].append((start, end, name, full))
        count, = db.execute("""
            SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
        """).fetchone()
    assert count == len(result) == 32
    return result


def one_step(streams):
    chains = []
    fused = []
    for stream in streams.values():
        for i, (_, _, name, kernel) in enumerate(stream):
            if name == "_residual_norm":
                fused.append(stream[i])
            if ("CUDAFunctor_add<c10::BFloat16>" in kernel and 0 < i < len(stream)-1
                    and "bfloat16_copy_kernel_cuda" in stream[i-1][3]
                    and stream[i+1][2] == "_decode_rmsnorm"):
                chains.append(stream[i-1:i+2])
    assert (len(chains), len(fused)) in ((128, 0), (0, 128))
    matched = fused or [node for chain in chains for node in chain]
    all_nodes = sorted(node for stream in streams.values() for node in stream)
    busy = end = 0
    for a, b, _, _ in all_nodes:
        busy += max(0, b - max(a, end))
        end = max(b, end)
    span = end - all_nodes[0][0]
    return dict(unfused_chains=len(chains), fused_nodes=len(fused),
                residual_phase_nodes=len(matched),
                residual_phase_ms=sum(b-a for a,b,_,_ in matched)/1e6,
                graph_nodes=len(all_nodes), graph_span_ms=span/1e6,
                gpu_busy_ms=busy/1e6, gap_ms=(span-busy)/1e6)


def analyze(path):
    steps = [one_step(x) for x in replays(path).values()]
    modes = {row["fused_nodes"] for row in steps}
    assert modes in ({0}, {128})
    mode = "candidate" if modes == {128} else "control"
    counts = {name: sorted({row[name] for row in steps}) for name in (
        "unfused_chains", "fused_nodes", "residual_phase_nodes", "graph_nodes")}
    times = {name: median(row[name] for row in steps) for name in ("graph_span_ms", "gap_ms")}
    times.update({name: fmean(row[name] for row in steps)
                  for name in ("residual_phase_ms", "gpu_busy_ms")})
    return mode, dict(file=path.name, replays=32, counts=counts, times_ms=times, steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    row = parser.parse_args()
    result = dict(analyze(trace) for trace in row.traces)
    assert len(result) == len(row.traces)
    print(json.dumps(result, indent=2, allow_nan=False))
