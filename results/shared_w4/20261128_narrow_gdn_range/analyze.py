"""Recompute the all-row sweep and verify its exact output contract."""
import json
from pathlib import Path
from statistics import median

runs = [json.loads(Path(f"{name}.json").read_text()) for name in ("forward","reverse")]
for key in ("gpu","torch","model_sha256","binary_sha256"):
    assert runs[0][key] == runs[1][key]
assert not runs[0]["reverse"] and runs[1]["reverse"]
rows = list(range(2,129))
arms = ("bn32","bm8_bn16_u32")
out = {}
for role in ("a","b"):
    first,last = [run["roles"][role] for run in runs]
    assert first["weights"]==last["weights"] and first["shape"]==last["shape"]==[48,5120]
    assert [c["rows"] for c in first["results"]]==rows
    assert [c["rows"] for c in last["results"]]==rows[::-1]
    role_report = {}
    for a,b in zip(first["results"],reversed(last["results"])):
        paired = []
        for case in (a,b):
            for arm in arms:
                checks = case["correctness"][arm]
                assert len(checks)==4 and all(c["bitwise_equal"] and c["max_abs"]==0 for c in checks)
                assert len(case["samples_ms"][arm])==4 and min(case["samples_ms"][arm])>0
            paired.extend(100*(1-t2/t1) for t1,t2 in zip(*(case["samples_ms"][arm] for arm in arms)))
        role_report[a["rows"]] = dict(median_pct=median(paired),wins=sum(x>0 for x in paired),pairs=len(paired))
    out[role] = role_report
print(json.dumps(out,indent=2))
