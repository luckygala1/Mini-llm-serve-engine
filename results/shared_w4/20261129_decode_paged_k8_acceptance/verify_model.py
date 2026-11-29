"""Recompute K8 27B Decode acceptance statistics from raw requests."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def audit(evidence, baseline, heldouts, micro):
    assert evidence["complete"] and evidence["timed_output_boundary"] == [33, 240]
    assert baseline["complete"] and baseline["timed_output_boundary"] == [33, 240]
    assert evidence["loaded"] == baseline["loaded"]
    for key in ("model_sha256", "config_sha256", "corpus_sha256"):
        assert evidence[key] == baseline[key] == heldouts[key]
    assert evidence["candidate_route_python_calls"] > 0
    assert evidence["gpu"] == micro["gpu"] == "NVIDIA GeForce RTX 5090"
    raw = evidence["real_attention"]["rows"]
    positions = sorted({row["output_index"] for row in raw})
    assert positions == [2, 25, 174, 175, 239]
    for position in positions:
        layer_rows = [row for row in raw if row["output_index"] == position]
        assert len(layer_rows) == 16 and len({row["layer"] for row in layer_rows}) == 16
        assert all(row["length"] == 2048 + position - 1 and row["values"] == 6144 for row in layer_rows)
    prompts = {**baseline["prompts"], **heldouts["prompts"]}
    assert set(evidence["cases"]) == set(prompts)
    results = {}
    for name, ids in prompts.items():
        case = evidence["cases"][name]
        assert case["prompt_ids"] == ids
        arms = [case["reference"], case["candidate"]]
        length = 256 if name in baseline["prompts"] else 128
        chunks = math.ceil(len(ids) / 128)
        if name in baseline["prompts"]:
            assert arms[0]["ids"] == baseline["cases"][name]["trials"][0]["token_ids"]
        for arm in arms:
            assert len(arm["ids"]) == length
            assert arm["finite_checks"] == chunks + length - 1
            assert [arm["graph"][k] for k in ("captures", "replays", "eager_fallbacks")] == [
                1, length - 1, chunks,
            ]
        first_diff = next((i for i, (a, b) in enumerate(zip(arms[0]["ids"], arms[1]["ids"], strict=True), 1)
                           if a != b), None)
        assert first_diff == case["first_token_difference"]
        teacher = case["teacher"]["steps"]
        assert [row["output_index"] for row in teacher] == list(range(2, length + 1))
        assert all(row["values"] == 248320 for row in teacher)
        assert [row["reference_id"] for row in teacher] == arms[0]["ids"][1:]
        teacher_diff = [row["output_index"] for row in teacher if row["reference_id"] != row["candidate_id"]]
        assert case["teacher"]["first_argmax_difference"] == (teacher_diff[0] if teacher_diff else None)
        result = dict(free_ids_matched=first_diff is None, first_free_token_difference=first_diff,
                      teacher_argmax_differences=teacher_diff,
                      teacher_equal=sum(row["different"] == 0 for row in teacher),
                      teacher_count=len(teacher), teacher_max_abs=max(row["max_abs"] for row in teacher))
        if "performance" in case:
            assert name in baseline["prompts"] and first_diff is None
            pairs = case["performance"]["pairs"]
            assert len(pairs) == 4
            summary = [[], []]
            for pair in pairs:
                for arm, item in enumerate(pair):
                    stamps = item["timestamps_ns"]
                    assert len(stamps) == length and all(y > x for x, y in zip(stamps, stamps[1:]))
                    assert item["graph"]["captures"] == 0 and item["graph"]["reuses"] == 1
                    assert item["graph"]["replays"] == length - 1
                    assert item["ids"] == arms[0]["ids"] and item["finite_checks"] == 0
                    measured = (stamps[239] - stamps[32]) / 207e6
                    assert math.isclose(measured, item["tpot_ms"])
                    summary[arm].append(measured)
            drops = [100 * (1 - new / old) for old, new in zip(*summary, strict=True)]
            assert math.isclose(median(drops), case["performance"]["median_paired_drop_pct"])
            result.update(reference_tpot_ms=median(summary[0]), candidate_tpot_ms=median(summary[1]),
                          paired_drops_pct=drops, median_paired_drop_pct=median(drops),
                          wins=sum(drop > 0 for drop in drops))
        results[name] = result
    return dict(layer_samples=len(raw), layer_exact=sum(row["different"] == 0 for row in raw),
                layer_different_values=sum(row["different"] for row in raw),
                layer_max_abs=max(row["max_abs"] for row in raw),
                real_attention_paired_timing=evidence["real_attention"]["paired_timing"],
                cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "baseline", "heldouts", "micro"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(*(read(getattr(args, name)) for name in ("evidence", "baseline", "heldouts", "micro"))),
                     indent=2, allow_nan=False))
