"""Synthetic reporting fixtures only; no CUDA measurements."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from validate_group128_sweep import validate


@pytest.fixture
def report():
    artifacts = {}
    for w in (4, 8, 16):
        name = f"group128_w{w}"
        artifacts[name] = dict(warps=w, threads=32*w, symbol="int4_gemv_" + name)
    cases = []
    for shape, n, k in [("gate_up", 17408, 5120), ("down", 5120, 17408)]:
        trials = [dict(pair=i, backend=name, us_per_gemv=1.0)
                  for i in range(5) for name in ("warp_reduce", *artifacts)]
        cases.append(dict(case=shape, N=n, K=k, correctness={"passed": True}, trials=trials,
                          weight_copies=9, graph_calls=36, replays_per_trial=8,
                          paired_comparisons={"warp_reduce_over_" + name:
                                              dict(ratios=[1.] * 5, median_ratio=1.) for name in artifacts}))
    return dict(passed=True, arguments={"backend": "group128_sweep"}, output_contract="fp32",
                extension_artifacts=artifacts, cases=cases)


def test_requires_full_matrix(report):
    assert len(validate(report)) == 6
    report["cases"][0]["trials"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        validate(report)


def test_rejects_previous_ab(report):
    report["arguments"]["backend"] = "group128_ab"
    with pytest.raises(ValueError, match="sweep"):
        validate(report)
