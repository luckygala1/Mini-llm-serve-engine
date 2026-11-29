"""Validate the 27B tail diagnosis and aggregate differences by arithmetic."""
import argparse
import json
from pathlib import Path


def audit(result, prior):
    assert result["complete"] and prior["complete"]
    assert result["gpu"] == "NVIDIA GeForce RTX 5090"
    for key in ("model_sha256", "config_sha256", "candidate_binary_sha256"):
        assert result[key] == prior[key]
    old = prior["cases"]["wiki2048"]
    assert result["prompt_ids"] == old["prompt_ids"]
    assert result["teacher_ids"] == old["reference"]["ids"]
    first = next(row["output_index"] for row in old["teacher"]["steps"] if row["different"])
    assert result["first_prior_model_difference"] == first
    steps = (*range(127, 138), 145, 163, 174, 175, 200, 239, 255)
    samples = result["snapshots"]
    assert len(samples) == len(steps) * 16
    assert sorted({r["output_index"] for r in samples}) == sorted(steps)
    for i in steps:
        batch = [r for r in samples if r["output_index"] == i]
        assert len({r["layer"] for r in batch}) == len(batch) == 16
        assert all(r["length"] == 2048 + i - 1 for r in batch)
    names = tuple(samples[0]["variants"])
    summaries = {}
    for name in names:
        errors = [(r, r["variants"][name]) for r in samples]
        assert all(x["values"] == 6144 for _, x in errors)
        different = [dict(output_index=r["output_index"], layer=r["layer"], **x)
                     for r, x in errors if x["different"]]
        summaries[name] = dict(exact_samples=len(samples) - len(different),
                               different_values=sum(r["different"] for r in different),
                               max_abs=max(x["max_abs"] for _, x in errors),
                               nonidentical_layers=different)
    eligible = [mode for mode, row in summaries.items() if row["different_values"] == 0]
    assert set(result["all_snapshot_exact_modes"]) == set(eligible)
    graph = result["reference_graph"]
    assert (graph["captures"], graph["replays"], graph["eager_fallbacks"]) == (1, 255, 16)
    teacher = {}
    for name, case in result["teacher"].items():
        rows = case["rows"]
        assert [r["output_index"] for r in rows] == list(range(2, len(rows) + 2))
        assert all(r["values"] == 248320 for r in rows)
        assert [r["reference_argmax"] for r in rows] == result["teacher_ids"][1:1 + len(rows)]
        changes = [r["output_index"] for r in rows if r["different"]]
        wrong = [r["output_index"] for r in rows if r["reference_argmax"] != r["candidate_argmax"]]
        assert case["first_value_difference"] == (changes[0] if changes else None)
        assert case["first_argmax_difference"] == (wrong[0] if wrong else None)
        teacher[name] = dict(mode=case["mode"], total_steps=len(rows),
                             exact_steps=len(rows) - len(changes), first_logit_difference=case["first_value_difference"],
                             first_argmax_difference=case["first_argmax_difference"],
                             max_abs=max(r["max_abs"] for r in rows))
    assert teacher["prior_post_norm"]["first_logit_difference"] == first
    tile = result["tile_isolation"]
    isolation = {key: [r["tile"] for r in tile["rows"] if r["variants"][key]["different"]]
                 for key in names} if tile else None
    return dict(sample_count=len(samples), summaries=summaries, qk_checks=result["qk_checks"],
                tile_location={k: tile[k] for k in ("output_index", "layer")} if tile else None,
                tile_isolation=isolation, teacher=teacher, selected=result["full_candidate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.result.read_text()), json.loads(args.prior.read_text())),
                     indent=2, allow_nan=False))
