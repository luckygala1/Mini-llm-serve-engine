"""Validate the fixed four-way FP32 run and print per-shape paired statistics."""
import json
import math
import statistics
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(report):
    warps = {"group128_w4": 4, "group128_w8": 8, "group128_w16": 16}
    names = {"warp_reduce", *warps}
    require(report["passed"] is True and report["arguments"]["backend"] == "group128_sweep"
            and report["output_contract"] == "fp32", "expected a successful FP32 sweep")
    cases = report["cases"]
    require(len(cases) == 2 and {(c["case"], c["N"], c["K"]) for c in cases}
            == {("gate_up", 17408, 5120), ("down", 5120, 17408)}, "wrong shapes")
    for name, w in warps.items():
        a = report["extension_artifacts"][name]
        require((a["warps"], a["threads"], a["symbol"]) == (w, 32*w, "int4_gemv_" + name),
                f"wrong launch metadata for {name}")
    rows = []
    for case in cases:
        require(case["correctness"]["passed"] is True and
                (case["weight_copies"], case["graph_calls"], case["replays_per_trial"]) == (9, 36, 8),
                "wrong correctness or measurement configuration")
        trials = case["trials"]
        times = {(t["pair"], t["backend"]): t["us_per_gemv"] for t in trials}
        require(len(trials) == 20 and set(times) == {(i, n) for i in range(5) for n in names}
                and all(math.isfinite(t) and t > 0 for t in times.values()), "incomplete paired trials")
        for name in warps:
            ratios = [times[i, "warp_reduce"] / times[i, name] for i in range(5)]
            measured = case["paired_comparisons"]["warp_reduce_over_" + name]
            require(ratios == measured["ratios"] and statistics.median(ratios) == measured["median_ratio"],
                    f"inconsistent ratios for {name}")
            rows.append((case["case"], name, statistics.median(times[i, name] for i in range(5)),
                         statistics.median(ratios), sum(r > 1 for r in ratios)))
    return rows


if __name__ == "__main__":
    print("shape backend median_us paired_ratio faster_rounds_out_of_5")
    for row in validate(json.loads(Path(sys.argv[1]).read_text())):
        print(*row)
