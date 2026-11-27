"""Validate the two sweep directions and report every row, including regressions."""
import json
from pathlib import Path
from statistics import median

runs = [json.loads(Path(f"{side}.json").read_text()) for side in ("forward", "reverse")]
lengths = list(range(49, 129))
for run, reverse in zip(runs, [False, True]):
    assert run["passed"] and run["pairs"] == 6 and run["reverse"] == reverse
    assert [row["rows"] for row in run["cases"]] == (lengths[::-1] if reverse else lengths)
for key in ("gpu", "torch", "checkpoint_sha", "weight_names", "activation_seed"):
    assert runs[0][key] == runs[1][key]

rows = {}
for forward, reverse in zip(runs[0]["cases"], reversed(runs[1]["cases"])):
    pairs = []
    medians = []
    for sample in (forward, reverse):
        assert sample["finite"] and sample["bitwise_equal"]
        old, new = sample["bm32_ms"], sample["bm64_ms"]
        assert len(old) == len(new) == 6 and all(x > 0 for x in old + new)
        values = [100 * (1 - b/a) for a, b in zip(old, new)]
        medians.append(median(values))
        pairs.extend(values)
    rows[forward["rows"]] = dict(run_medians_pct=medians, median_pct=median(pairs),
                                 wins=sum(x > 0 for x in pairs), pairs=len(pairs))
print(json.dumps(rows, indent=2))
