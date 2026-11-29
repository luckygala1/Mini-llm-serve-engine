"""Verify a corrected LM Head run and derive tables from raw Decode timestamps."""
import argparse
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


CONTEXTS = {"repeat128": 128, "wiki2048": 2048}
BOUNDARY = [33, 240]
MODEL_BYTES = (2542796800, 1984673536)
GIB = 2**30


def read_json(path):
    return json.loads(path.read_text())


def match_manifest(run):
    for record in (run / "source.sha256").read_text().splitlines():
        expected, relative = record.split()
        assert relative in {"workload.py", "run_single.py", "compare_logits.py"}, relative
        found = hashlib.sha256((run / relative).read_bytes()).hexdigest()
        assert found == expected, relative


def check_trials(report, name, expected):
    n = CONTEXTS[name]
    case = report["cases"][name]
    assert case["diagnostic"]["token_ids"] == expected[:40]
    assert case["graph_seed"]["token_ids"] == expected[:40]
    assert len(case["trials"]) == 3
    for trial in case["trials"]:
        assert trial["token_ids"] == expected
        stamps = trial["timestamps_ns"]
        assert len(stamps) == len(expected) and stamps == sorted(stamps)
        measured = (stamps[BOUNDARY[1] - 1] - stamps[BOUNDARY[0] - 1]) / 207e6
        assert isclose(trial["tpot_ms"], measured)
        assert trial["steady_steps"] == 207
        graph = trial["graph"]
        assert (graph["captures"], graph["replays"], graph["reuses"]) == (0, 255, 1)
        assert graph["eager_fallbacks"] == n // 128 and graph["discarded_tokens"] == 0
    return case["trials"]


def check_logits(comparison, n, expected):
    prefill, decode = comparison["prefill"], comparison["decode"]
    assert len(prefill) == n // 128 and len(decode) == 39
    assert all(row["changed"] == 0 and row["max_abs"] == 0 for row in prefill)
    for row, token in zip(decode, expected[1:40], strict=True):
        assert row["left_argmax"] == row["right_argmax"] == token
        assert isfinite(row["max_abs"]) and isfinite(row["relative_l2"])
    return {
        "decode_samples": len(decode),
        "prefill_samples": len(prefill),
        "decode_bitwise_equal": sum(row["changed"] == 0 for row in decode),
        "max_abs": max(row["max_abs"] for row in decode),
        "max_relative_l2": max(row["relative_l2"] for row in decode),
    }


def analyze(run, baseline):
    match_manifest(run)
    assert "SINGLE_HEAD_RETEST_COMPLETE" in (run / "run.log").read_text()
    assert "SINGLE_HEAD_LOGITS_COMPLETE" in (run / "compare_logits.log").read_text()
    dense, packed = (read_json(run / f"{arm}.json") for arm in ("dense", "packed"))
    diff = read_json(run / "logit_compare.json")
    history = {engine: read_json(baseline / f"{engine}.json")
               for engine in ("mini", "vllm", "sglang")}
    for other in (dense, *history.values()):
        for key in ("model_sha256", "config_sha256", "prompts", "timed_output_boundary"):
            assert other[key] == packed[key], key
    assert packed["timed_output_boundary"] == BOUNDARY
    assert dense["gpu"] == packed["gpu"] and "5090" in packed["gpu"]
    assert dense["torch"] == packed["torch"]
    assert dense["loaded"] == packed["loaded"] and packed["loaded"]["packed_linears"] == 496
    assert dense["gemv_routes"] == packed["gemv_routes"]
    assert dense["packed_bytes"] == packed["packed_bytes"]
    assert dense["complete"] and packed["complete"]
    assert dense["fuse_gdn_ab_gates"] and packed["fuse_gdn_ab_gates"]
    assert dense["gdn_lane_pack"] and packed["gdn_lane_pack"]
    assert (dense["head"]["bytes"], packed["head"]["bytes"]) == MODEL_BYTES
    assert not dense["head"]["packed"] and packed["head"]["packed"]
    assert packed["head"]["bitwise_weight_reconstruction"]
    assert len(packed["head"]["unpack_ms"]) == 5
    cases = {}
    for name, n in CONTEXTS.items():
        expected = history["vllm"]["cases"][name]["trials"][0]["token_ids"]
        assert len(expected) == 256
        arms = [check_trials(report, name, expected) for report in (dense, packed)]
        dense_times, packed_times = ([t["tpot_ms"] for t in trials] for trials in arms)
        old, new = median(dense_times), median(packed_times)
        old_mini = median(t["tpot_ms"] for t in history["mini"]["cases"][name]["trials"])
        external = {}
        for engine in ("vllm", "sglang"):
            samples = history[engine]["cases"][name]["trials"]
            divergences = [next((i for i, (a, b) in enumerate(zip(t["token_ids"], expected), 1)
                                 if a != b), None) for t in samples]
            tpot = median(t["tpot_ms"] for t in samples)
            external[engine] = {"tpot_ms": tpot, "tokens_per_s": 1000/tpot,
                                "first_divergent_output": divergences}
        cases[name] = {
            "context_tokens": n,
            "dense_tpot_ms": old,
            "packed_tpot_ms": new,
            "dense_trials_ms": dense_times,
            "packed_trials_ms": packed_times,
            "delta_median_pct": 100*(1-new/old),
            "delta_history_mini_pct": 100*(1-new/old_mini),
            "packed_tokens_per_s": 1000/new,
            "ttft_median_ms": [median(t["ttft_ms"] for t in arm) for arm in arms],
            "peak_allocated_gib": [max(t["peak_bytes"] for t in arm)/GIB for arm in arms],
            "logits": check_logits(diff[name], n, expected),
            "historical_external": external,
        }
    return {
        "gpu": packed["gpu"],
        "torch": packed["torch"],
        "model_sha256": packed["model_sha256"],
        "head_storage_bytes": MODEL_BYTES,
        "resident_allocated_gib": [report["resident_after_load"]/GIB for report in (dense, packed)],
        "unpack_median_ms": median(packed["head"]["unpack_ms"]),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.baseline), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
