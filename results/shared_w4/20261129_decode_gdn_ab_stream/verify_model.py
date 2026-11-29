"""Recompute paired TPOT and verify the retained GDN auxiliary-stream evidence."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def check_request(row, expected, prefill, *, seed):
    stamps = row["timestamps_ns"]
    assert row["token_ids"] == expected and len(stamps) == 256
    assert all(a < b for a, b in zip(stamps, stamps[1:]))
    graph = row["graph"]
    keys = ("captures", "reuses", "replays", "eager_fallbacks", "discarded_tokens")
    assert [graph[key] for key in keys] == [int(seed), int(not seed), 255, prefill, 0]
    return (stamps[239] - stamps[32]) / 207e6


def verify_streams(streams):
    assert streams["replays"] == 32 and len(streams["streams"]) == 2
    gates = {"int4_gemv_warp_reduce_kernel": 1536, "_gdn_ab_gates": 1536}
    branch = [{entry["symbol"]:entry["total_calls"] for entry in stream["kernels"]}
              for stream in streams["streams"]]
    gate_index, = [i for i, kernels in enumerate(branch) if any(symbol in kernels for symbol in gates)]
    assert {symbol:branch[gate_index][symbol] for symbol in gates} == gates
    qkvz = "int4_gemv_symmetric_rowpair_kernel"
    assert branch[1-gate_index][qkvz] == 1536
    overlaps = [row["ms_per_decode"] for row in streams["kernel_pair_overlap"]
                if qkvz in (row["primary"], row["secondary"])
                and (row["primary"] in gates or row["secondary"] in gates)]
    assert len(overlaps) == 2 and min(overlaps) > 0
    return dict(gates_stream=streams["streams"][gate_index]["id"], gate_calls=gates,
                qkvz_stream=streams["streams"][1-gate_index]["id"], overlap_ms=sum(overlaps))


def summarize(baseline, report, profile, streams):
    assert report["complete"] and report["numeric_gate_passed"] and not report["profile"]
    assert profile["complete"] and profile["profile"]
    for key in ("model_sha256", "config_sha256", "loaded"):
        assert baseline[key] == report[key] == profile[key]
    assert report["timed_output_boundary"] == [33, 240]
    results = {}
    assert set(report["cases"]) == set(baseline["prompts"])
    for name, case in report["cases"].items():
        expected = baseline["cases"][name]["trials"][0]["token_ids"]
        ids = baseline["prompts"][name]
        prefill = math.ceil(len(ids) / 128)
        assert case["input_ids"] == ids
        assert case["first_differing_output"] is None and case["bitwise_logits"] == 255
        assert case["capture_aux_launches"] == {"warmup": 96, "capture": 48}
        assert len(case["shared_decode_logits"]) == 255
        assert all(row["mismatches"] == row["max_abs"] == row["relative_l2"] == 0
                   for row in case["shared_decode_logits"])
        check_request(case["baseline"], expected, prefill, seed=True)
        check_request(case["candidate"], expected, prefill, seed=True)
        samples = {"baseline": [], "candidate": []}
        assert len(case["pairs"]) == 6
        for pair in case["pairs"]:
            for name_arm, row in pair.items():
                value = check_request(row, expected, prefill, seed=False)
                assert math.isclose(value, row["tpot_ms"], rel_tol=1e-12)
                samples[name_arm].append(value)
        drops = [100 * (1 - optimized / control) for control, optimized
                 in zip(samples["baseline"], samples["candidate"], strict=True)]
        assert all(math.isclose(x, y, abs_tol=1e-10) for x, y
                   in zip(drops, case["paired_drops_pct"], strict=True))
        assert case["wins"] == sum(x > 0 for x in drops)
        results[name] = dict(median_tpot_ms={arm: median(values) for arm, values in samples.items()},
                             paired_drops_pct=drops, paired_drop_pct=median(drops), wins=case["wins"])

    trace = profile["cases"]["repeat128"]
    assert trace["capture_aux_launches"] == {"warmup": 96, "capture": 48}
    assert trace["input_ids"] == baseline["prompts"]["repeat128"]
    check_request(trace["captured"], baseline["cases"]["repeat128"]["trials"][0]["token_ids"], 1, seed=False)
    return dict(cases=results, stream_evidence=verify_streams(streams))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "model_ab", "profile", "streams"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = [json.loads(path.read_text()) for path in (args.baseline, args.model_ab, args.profile, args.streams)]
    print(json.dumps(summarize(*data), indent=2, allow_nan=False))
