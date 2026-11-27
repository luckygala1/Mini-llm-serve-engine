import json
from pathlib import Path
from statistics import median
r=json.loads(Path('result.json').read_text())
assert r['passed'] and len(r['requests'])==154
summary={}
for length in (16,17,32,33,48,49,64,65,80,81,128):
    rows=[t for t in r['requests'] if t['length']==length]
    assert len(rows)==14 and len(r['step_errors'][str(length)])==20
    assert all(t['finite'] and t['bitwise_equal'] for t in r['step_errors'][str(length)])
    dispatch = [t['dispatch'].get('ordered_bm32_bn32',0) for t in rows[:2]]
    assert dispatch[1]-dispatch[0] == (48 if 17<=length<=32 or 49<=length<=64 or 81<=length<=128 else 0)
    measured=rows[2:]
    pairs=[sorted(measured[i:i+2],key=lambda t:t['ordered_prefill']) for i in range(0,12,2)]
    assert all([t['ordered_prefill'] for t in pair]==[False,True] for pair in pairs)
    summary[length]={}
    for field in ('ttft_ms','total_ms','tpot_ms'):
        reductions=[100*(1-b[field]/a[field]) for a,b in pairs]
        summary[length][field]=dict(baseline_ms=median(a[field] for a,b in pairs),
                                     tiled_ms=median(b[field] for a,b in pairs),
                                     median_paired_reduction_pct=median(reductions),
                                     wins=sum(v>0 for v in reductions),paired_reductions_pct=reductions)
print(json.dumps(summary,indent=2))
