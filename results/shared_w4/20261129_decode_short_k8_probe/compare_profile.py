"""Attribute the short K8 versus varlen SDPA node traces for 32 matched Replays."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sqlite3


def load_analyzer(name):
    script = Path(__file__).resolve().parent.parent / "20261129_decode_sglang_nodes" / "analyze_streams.py"
    spec = spec_from_file_location(name, script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.analyze


VARLEN = ("fmha_cutlassF_bf16_aligned_32x128_gmem_sm80", "gather_kv")
K8 = ("qk_k8", "prepare_probs", "pv_k8", "merge_tiles")


def arm(path):
    report = load_analyzer("decode_graph_streams")(path)
    stats = {key: report[key] for key in (
        "replays", "graph_span_median_ms", "gpu_busy_mean_ms", "graph_internal_gap_median_ms",
        "stream_overlap_mean_ms")}
    assert stats["replays"] == 32
    by_name = {}
    for stream in report["streams"]:
        for group in stream["kernels"]:
            name = group["symbol"]
            count, elapsed = by_name.get(name, (0, 0.0))
            by_name[name] = (count + group["total_calls"], elapsed + group["ms_per_decode"])
    baseline = all(key in by_name for key in VARLEN)
    symbols, opposite = (VARLEN, K8) if baseline else (K8, VARLEN)
    assert all(key in by_name for key in symbols) and not any(key in by_name for key in opposite)
    assert all(by_name[key][0] == stats["replays"] * 16 for key in symbols)
    stats["attention_kernels"] = {k: dict(calls_per_step=16, mean_ms_per_step=by_name[k][1]) for k in symbols}
    stats["attention_ms_per_step"] = sum(by_name[k][1] for k in symbols)
    stats["graph_nodes_per_step"] = sum(count for count, _ in by_name.values()) / stats["replays"]
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as connection:
        launches = connection.execute("""
            SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds names ON names.id = r.nameId WHERE names.value LIKE 'cudaGraphLaunch%'
        """).fetchone()[0]
    assert launches == 32
    return ("varlen_sdpa" if baseline else "paged_k8"), stats, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs=2)
    args = parser.parse_args()
    arms = {}
    for path in args.traces:
        name, stats, streams = arm(path)
        assert name not in arms
        arms[name] = dict(source=path.name, stats=stats, streams=streams)
    assert set(arms) == {"varlen_sdpa", "paged_k8"}
    print(json.dumps(arms, indent=2, allow_nan=False))
