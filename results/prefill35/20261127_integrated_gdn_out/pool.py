"""Pool same-length formal pairs across the two independent, reversed runs."""
from pathlib import Path
from statistics import median
import json

runs = [json.loads(p.read_text()) for p in (Path("result.json"),Path("replicate/result.json"))]
for k in ("prompt_ids","checkpoint_index_sha256","torch","gpu"):
    assert runs[0][k] == runs[1][k]
lengths = [48,49,64,65,80,81,128]
out = {}
for length in lengths:
    arms = []
    reductions = {key:[] for key in ("ttft_ms","total_ms","tpot_ms")}
    ids = []
    for run in runs:
        assert run["passed"] and len(run["requests"]) == 98
        rows = [r for r in run["requests"] if r["length"] == length]
        assert len(rows) == 14 and [r["diagnostic"] for r in rows] == [True,True] + [False]*12
        errors = run["step_errors"][str(length)]
        assert len(errors) == 20 and all(r["finite"] and r["bitwise_equal"] for r in errors)
        ids.extend(tuple(r["ids"]) for r in rows)
        arms.append([r["ordered_prefill"] for r in rows[2:]])
        for i in range(2,14,2):
            a,b=sorted(rows[i:i+2],key=lambda r:r["ordered_prefill"])
            assert not a["ordered_prefill"] and b["ordered_prefill"]
            for k in reductions:
                reductions[k].append(100*(1-b[k]/a[k]))
    assert len(set(ids)) == 1 and all(a != b for a,b in zip(*arms))
    out[length] = {k:dict(median_pct=median(v),wins=sum(x>0 for x in v),pairs=len(v),paired_pct=v)
                   for k,v in reductions.items()}
print(json.dumps(out,indent=2))
