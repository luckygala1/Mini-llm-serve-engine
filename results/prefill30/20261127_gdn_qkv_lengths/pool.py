"""Summarize both execution orders and retain each length's paired result."""
from pathlib import Path
import json
import math
from statistics import median

runs = [json.loads(p.read_text()) for p in (Path("result.json"), Path("reverse/result.json"))]
for key in ("checkpoint_sha","activation_seed","weight_names","torch","gpu","pairs"):
    assert runs[0][key] == runs[1][key]
lengths = list(range(2,129))
assert all(r["passed"] and len(r["cases"]) == 127 for r in runs)
assert [c["rows"] for c in runs[0]["cases"]] == lengths
assert [c["rows"] for c in runs[1]["cases"]] == lengths[::-1]
per_length = {}
for a,b in zip(runs[0]["cases"],reversed(runs[1]["cases"])):
    changes = []
    for case in (a,b):
        assert case["finite"] and case["bitwise_equal"] and case["role"] == "linear_attn.in_proj_qkv"
        base,new = case["bm16_ms"],case["bm32_ms"]
        assert len(base) == len(new) == 6 and all(math.isfinite(t) and t>0 for t in base+new)
        batch = [100*(1-y/x) for x,y in zip(base,new)]
        assert median(batch) == case["reduction_pct"]
        changes.extend(batch)
    per_length[a["rows"]] = dict(median_pct=median(changes), wins=sum(v>0 for v in changes))
bands = {}
for lo,hi in ((2,16),(17,32),(33,48),(49,64),(65,80),(81,96),(97,112),(113,128)):
    segment = [per_length[n] for n in range(lo,hi+1)]
    pct = [r["median_pct"] for r in segment]
    bands[f"{lo}-{hi}"] = dict(min_pct=min(pct),max_pct=max(pct),median_pct=median(pct),
                               wins=sum(r["wins"] for r in segment),pairs=12*len(segment))
print(json.dumps(dict(bands=bands,per_length=per_length),indent=2))
