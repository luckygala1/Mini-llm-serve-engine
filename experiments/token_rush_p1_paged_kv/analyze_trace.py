"""Attribute real Graph nodes to preparation and physical KV writes."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import fmean, median

repo = Path(__file__).resolve().parents[2]
previous = repo / "results/shared_w4/20261129_decode_attention_prepare/analyze_trace.py"
spec = spec_from_file_location("attention_trace", previous)
reader = module_from_spec(spec)
spec.loader.exec_module(reader)


def analyze(path):
    cases = []
    for streams in reader.load_replays(path).values():
        writes, prepares, all_nodes = [], [], []
        for stream in streams.values():
            all_nodes.extend(stream)
            for i, row in enumerate(stream):
                if row[2] != "gather_kv":
                    continue
                stop = i
                if "index_copy_kernel_impl" in stream[i-1][3]:
                    assert "index_copy_kernel_impl" in stream[i-2][3]
                    writes.extend(stream[i-2:i])
                    stop -= 2
                assert stream[stop-1][2] == "_prepare"
                prepares.append(stream[stop-1])
        assert len(prepares) == 16 and len(writes) in (0, 32)
        span = max(x[1] for x in all_nodes) - min(x[0] for x in all_nodes)
        cases.append(dict(graph_nodes=len(all_nodes), write_nodes=len(writes),
                          write_ms=reader.durations(writes), prepare_ms=reader.durations(prepares),
                          graph_span_ms=span/1e6))
    assert len(cases) == 32
    counts = {k: {s[k] for s in cases} for k in ("graph_nodes", "write_nodes")}
    assert all(len(x) == 1 for x in counts.values())
    return dict(counts={k: x.pop() for k, x in counts.items()},
                write_ms_mean=fmean(r["write_ms"] for r in cases),
                prepare_ms_mean=fmean(r["prepare_ms"] for r in cases),
                graph_span_ms_median=median(r["graph_span_ms"] for r in cases), replays=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    report = {"control": analyze(args.control), "candidate": analyze(args.candidate)}
    assert report["control"]["counts"]["write_nodes"] == 32
    assert report["candidate"]["counts"]["write_nodes"] == 0
    print(json.dumps(report, indent=2, allow_nan=False))
