"""Recalculate paired reductions and summarize contiguous tile regimes."""
import json
import math
from pathlib import Path
from statistics import median

data = json.loads(Path("result.json").read_text())
assert data["passed"] and data["pairs"] == 6
cases = data["cases"]
assert [c["rows"] for c in cases] == list(range(2, 129))
for case in cases:
    assert case["role"] == "linear_attn.in_proj_qkv" and case["finite"] and case["bitwise_equal"]
    a, b = case["bm16_ms"], case["bm32_ms"]
    assert len(a) == len(b) == 6 and all(math.isfinite(t) and t > 0 for t in a+b)
    changes = [100*(1-y/x) for x,y in zip(a,b)]
    assert median(changes) == case["reduction_pct"] and sum(c>0 for c in changes) == case["wins"]

summary = {}
for lo, hi in [(2,16), (17,32), (33,48), (49,64), (65,80), (81,96), (97,112), (113,128)]:
    subset = [c for c in cases if lo <= c["rows"] <= hi]
    pct = [c["reduction_pct"] for c in subset]
    summary[f"{lo}-{hi}"] = dict(lengths=len(subset), positive_lengths=sum(x>0 for x in pct),
                                  all_six_faster_lengths=sum(c["wins"]==6 for c in subset),
                                  faster_pairs=sum(c["wins"] for c in subset), pairs=6*len(subset),
                                  min_paired_pct=min(pct), max_paired_pct=max(pct),
                                  median_of_length_medians_pct=median(pct))
print(json.dumps(summary,indent=2))
