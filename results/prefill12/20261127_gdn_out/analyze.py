import json
from pathlib import Path
from statistics import median

run = json.loads(Path('result.json').read_text())
def paired(base, new):
    assert len(base) == len(new) > 0
    ratios = [a/b for a,b in zip(base,new)]
    savings = [100*(1-b/a) for a,b in zip(base,new)]
    return dict(pairs=len(ratios), baseline_median_ms=median(base), ordered_median_ms=median(new),
                median_paired_ratio=median(ratios), median_paired_reduction_pct=median(savings),
                ordered_faster=sum(r>1 for r in ratios), paired_ratios=ratios)
out = {'projection_gpu_ms':paired(*run['micro']['ms'])}
if run.get('passed'):
    measured = [r for r in run['requests'] if not r['diagnostic']]
    assert len(measured)==12
    pairs=[sorted(measured[i:i+2],key=lambda r:r['ordered_out']) for i in range(0,12,2)]
    assert all([r['ordered_out'] for r in pair]==[False,True] for pair in pairs)
    for field in ('ttft_ms','total_ms','tpot_ms'):
        out[field] = paired([a[field] for a,b in pairs],[b[field] for a,b in pairs])
print(json.dumps(out,indent=2))
