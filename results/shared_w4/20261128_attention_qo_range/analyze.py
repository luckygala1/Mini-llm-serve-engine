"""Check all ordered outputs and quantify the tile crossover by row and role."""
import itertools
import json
from pathlib import Path
from statistics import median

runs = [json.loads(Path(f"{direction}.json").read_text()) for direction in ("forward","reverse")]
names = ("bn32", "ordered_bm32_bn32", "ordered_bm64_bn32")
for a,b in zip(runs, [False,True]):
    assert a["reverse"] == b
for k in ("model_sha256","gpu","torch"):
    assert runs[0][k] == runs[1][k]
result = {}
for role in ("q","o"):
    left,right=(run["roles"][role] for run in runs)
    assert left["weights"]==right["weights"] and left["shape"]==right["shape"]
    rows={}
    for f,r in zip(left["results"], reversed(right["results"])):
        assert f["rows"]==r["rows"]
        for sample in (f,r):
            assert all(len(sample["correctness"][n])==4 and all(x["bitwise_equal"] for x in sample["correctness"][n])
                       for n in names)
            assert all(len(sample["samples_ms"][n])==6 and min(sample["samples_ms"][n])>0 for n in names)
        faster=[]
        for sample in (f,r):
            faster.append(min(names,key=lambda n:median(sample["samples_ms"][n])))
        paired={}
        for name in names[1:]:
            drops=[100*(1-b/a) for s in (f,r)
                   for a,b in zip(s["samples_ms"][names[0]],s["samples_ms"][name])]
            paired[name]=dict(median_pct=median(drops), wins=sum(x>0 for x in drops), pairs=12)
        rows[f["rows"]]=dict(winners=faster, paired=paired)
    assert list(rows)==list(range(49,129))
    ranges=[dict(winners=win,rows=list(group)) for win,group in itertools.groupby(rows,lambda i:rows[i]["winners"])]
    result[role]=dict(rows=rows,winner_ranges=ranges)
print(json.dumps(result,indent=2))
