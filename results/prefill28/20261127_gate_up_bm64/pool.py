"""Summarize both fixed-order runs, giving each recorded pair equal weight."""
from pathlib import Path
from statistics import median
import json

runs = [json.loads(p.read_text()) for p in (Path("result.json"), Path("replicate/result.json"))]
for r in runs:
    assert r["passed"] and len(r["requests"]) == 14 and len(r["step_errors"]) == 20
    assert all(e["bitwise_equal"] and e["finite"] for e in r["step_errors"] + r["micro"]["checks"])
assert all(runs[0][k] == runs[1][k] for k in ("prompt_ids", "checkpoint_index_sha256", "gpu", "torch"))
assert len({tuple(row["ids"]) for r in runs for row in r["requests"]}) == 1
assert all(a["bm64"] != b["bm64"] for a,b in zip(runs[0]["requests"][2:], runs[1]["requests"][2:]))
comparisons = [json.loads(p.read_text()) for p in (Path("comparison.json"),Path("replicate/comparison.json"))]
summary = {}
for metric in comparisons[0]:
    ratios = [x for report in comparisons for x in report[metric]["paired_ratios"]]
    reductions = [100*(1-1/x) for x in ratios]
    summary[metric] = dict(pairs=len(ratios), wins=sum(x>0 for x in reductions),
                           median_reduction_pct=median(reductions), worst_pct=min(reductions), best_pct=max(reductions))
print(json.dumps(summary, indent=2))
