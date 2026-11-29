"""Review real-Q/K/V results without conflating kernel timing with engine TPOT."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


OUTPUT_INDICES = (2, 16, 17, 25, 174, 175)
TIMED = ("25", "175")
EXPECTED_CASE = "wiki2048"
N_LAYERS = 16


def review(report):
    assert report["experiment"] == "sdpa_value_width"
    assert report["complete"] and "5090" in report["gpu"]
    assert set(report["cases"]) == {EXPECTED_CASE}
    case = report["cases"][EXPECTED_CASE]
    assert case["blocks"] == 144 and len(case["prompt_ids"]) == 2048
    assert len(case["token_ids"]) == 175
    assert (case["graph"]["captures"], case["graph"]["replays"]) == (1, 174)
    rows = case["rows"]
    actual = {(row["output_index"], row["slot"]) for row in rows}
    expected = {(step, slot) for step in OUTPUT_INDICES for slot in range(N_LAYERS)}
    assert len(rows) == len(expected) and actual == expected
    assert all(row["seq_len"] == 2048 + row["output_index"] - 1 for row in rows)
    candidates = {}
    timings = case["timings"]
    for name in ("value_splits1", "value_splits2", "value_splits4"):
        results = [row["variants"][name]["vs_compact"] for row in rows if name in row["variants"]]
        rates = {}
        if len(results) == len(rows) and name not in report["errors"]:
            assert set(timings) == set(TIMED)
            for step, result in timings.items():
                old, new = (result[k]["samples_us"] for k in ("compact", name))
                assert len(old) == len(new) == 10
                assert all(isfinite(t) and t > 0 for t in (*old, *new))
                delta = median(100*(1-b/a) for a,b in zip(old, new, strict=True))
                assert isclose(delta, result[name]["paired_drop_pct"], abs_tol=1e-9)
                rates[step] = dict(reference_median_us=median(old), candidate_median_us=median(new),
                                   paired_median_drop_pct=delta,
                                   faster_pairs=sum(b<a for a,b in zip(old,new,strict=True)))
        assert all(r["count"] == 24*256 and isfinite(r["max_abs"]) and isfinite(r["relative_l2"]) for r in results)
        assert all(r["bitwise_equal"] == (r["different_values"] == 0) for r in results)
        candidates[name] = dict(
            error=report["errors"].get(name), compared=len(results),
            bitwise_equal=sum(r["bitwise_equal"] for r in results),
            max_abs=max((r["max_abs"] for r in results), default=None),
            max_relative_l2=max((r["relative_l2"] for r in results), default=None),
            timings=rates,
        )
    control = candidates["value_splits1"]
    assert control["error"] is None and control["bitwise_equal"] == len(expected) and set(control["timings"]) == set(TIMED)
    return dict(real_qkv_samples=len(expected), variants=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    opts = parser.parse_args()
    print(json.dumps(review(json.loads(opts.report.read_text())), indent=2, allow_nan=False))
