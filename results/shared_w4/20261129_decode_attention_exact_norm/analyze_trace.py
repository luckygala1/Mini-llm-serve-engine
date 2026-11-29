"""Compare QKV preparation in two 32-Replay Nsight SQLite traces."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import fmean, median


previous = Path(__file__).resolve().parents[1] / "20261129_decode_attention_prepare/analyze_trace.py"
spec = importlib.util.spec_from_file_location("attention_trace", previous)
earlier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(earlier)


def analyze(path):
    steps = [earlier.one_step(streams) for streams in earlier.load_replays(path).values()]
    counts = {key: {step[key] for step in steps} for key in ("prep_nodes", "graph_nodes")}
    assert all(len(values) == 1 for values in counts.values())
    counts = {key: values.pop() for key, values in counts.items()}
    assert all(step["prep_symbols"].get("_prepare") == 16 for step in steps)
    assert counts["prep_nodes"] in (192, 64, 16)
    result = dict(file=path.name, replays=len(steps), counts=counts, steps=steps)
    result["prep_ms_mean"] = fmean(step["prep_ms"] for step in steps)
    result["graph_span_ms_median"] = median(step["graph_span_ms"] for step in steps)
    result["graph_gap_ms_median"] = median(step["graph_gap_ms"] for step in steps)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    control = analyze(args.control)
    assert control["counts"]["prep_nodes"] == 192
    result = {"control": control}
    if args.candidate:
        candidate = analyze(args.candidate)
        assert candidate["counts"]["prep_nodes"] < control["counts"]["prep_nodes"]
        assert control["counts"]["prep_nodes"] - candidate["counts"]["prep_nodes"] == (
            control["counts"]["graph_nodes"] - candidate["counts"]["graph_nodes"]
        )
        result["candidate"] = candidate
    print(json.dumps(result, indent=2, allow_nan=False))
