"""Extract Grid and per-step time for the three current projection routes."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import fmean


def analyze(path):
    events = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for corr, stream, start, end, name, grid, block in db.execute("""
            SELECT k.correlationId, k.streamId, k.start, k.end, s.value, k.gridX, k.blockX
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.graphNodeId > 0 ORDER BY k.start
        """):
            events[corr][stream].append((start, end, name, grid, block))
    keys = {"mlp_down": 64, "attention_out": 16, "gdn_out": 48}
    configs = defaultdict(set)
    samples = defaultdict(list)
    for streams in events.values():
        current = defaultdict(list)
        for nodes in streams.values():
            for i, node in enumerate(nodes):
                if node[2] == "int4_down_fixed_pairs":
                    current["mlp_down"].append(node)
                elif node[2] == "_gated_decode_norm":
                    assert nodes[i+1][2] == "int4_gemv_group128_kernel"
                    current["gdn_out"].append(nodes[i+1])
                elif node[2] == "fmha_cutlassF_bf16_aligned_32x128_gmem_sm80":
                    projection = next(x for x in nodes[i+1:i+5] if x[2] == "int4_gemv_group128_kernel")
                    current["attention_out"].append(projection)
        assert {k: len(v) for k, v in current.items()} == keys
        for key, nodes in current.items():
            samples[key].append(sum(b-a for a,b,*_ in nodes))
            configs[key].update((x[2], x[3], x[4]) for x in nodes)
    assert len(events) == 32
    return dict(trace_sha256=sha256(path.read_bytes()).hexdigest(), replays=len(events),
                cases={key: dict(launches=keys[key], launch_geometry=sorted(configs[key]),
                                 cumulative_us=fmean(samples[key])/1000, replay_ns=samples[key])
                       for key in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    a = parser.parse_args()
    print(json.dumps(analyze(a.sqlite), indent=2, allow_nan=False))
