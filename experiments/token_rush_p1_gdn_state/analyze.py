"""Verify the recurrent-copy dependency in a CUDA Graph node capture."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import fmean


def analyze(path):
    events, copies = defaultdict(list), defaultdict(list)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for correlation, stream, start, end, name in db.execute("""
            SELECT k.correlationId, k.streamId, k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.graphNodeId > 0 ORDER BY k.start
        """):
            events[correlation, stream].append((start, end, name))
        for correlation, stream, start, end in db.execute("""
            SELECT correlationId, streamId, start, end
            FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes = 3145728 AND graphNodeId > 0
        """):
            copies[correlation, stream].append((start, end))

    result = defaultdict(lambda: defaultdict(list))
    for (graph, stream), nodes in events.items():
        for i, (start, end, name) in enumerate(nodes):
            if name in {"_conv_pack", "_gdn_ab_gates", "_gated_decode_norm"}:
                result[graph][name].append(end - start)
            if name != "fused_recurrent_gated_delta_rule_fwd_kernel":
                continue
            assert nodes[i + 1][2] == "_gated_decode_norm"
            assert nodes[i + 2][2] == "int4_gemv_group128_kernel"
            result[graph]["recurrent"].append(end - start)
            result[graph]["out_projection"].append(nodes[i + 2][1] - nodes[i + 2][0])
            transfers = [b - a for a, b in copies[graph, stream] if end <= a <= b <= nodes[i + 1][0]]
            assert len(transfers) <= 1
            result[graph]["state_d2d"].extend(transfers)

    assert len(result) == 32
    replays = []
    for graph in sorted(result):
        d = result[graph]
        assert all(len(d[key]) == 48 for key in ("recurrent", "out_projection", "_gdn_ab_gates", "_gated_decode_norm", "_conv_pack"))
        assert len(d["state_d2d"]) in (0, 48)
        replays.append({key: dict(count=len(v), sum_ns=sum(v)) for key, v in d.items()})
    groups = {
        key: dict(count=list(sorted({r[key]["count"] for r in replays})),
                  cumulative_mean_us=fmean(r[key]["sum_ns"] for r in replays)/1000)
        for key in replays[0]
    }
    assert sum(row["state_d2d"]["count"] for row in replays) == sum(map(len, copies.values()))
    return dict(sqlite_sha256=sha256(path.read_bytes()).hexdigest(), events_per_graph=groups,
                state_copy_bytes=3145728, replays=replays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.sqlite), indent=2, allow_nan=False))
