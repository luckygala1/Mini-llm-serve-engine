import json
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
flag = sys.argv[2]
assert flag in ('shared','one_warmup')
data = json.loads((root/'result.json').read_text())
report = {}
for length in (64,128):
    rows = [r for r in data['trials'] if r['length']==length]
    assert len(rows)==14 and len(rows[0]['ids'])==20
    assert all(r['ids']==rows[0]['ids'] for r in rows)
    assert all(r.get('max_abs_vs_baseline')==0 for r in rows[:2])
    assert all((r['graph']['captures'],r['graph']['replays'],r['graph']['eager_fallbacks'])==(1,19,1) for r in rows)
    stats = {}
    for metric in ('ttft_ms','first_decode_ms','tpot_ms','total_ms','peak_bytes'):
        old,new=[],[]
        for i in range(2,14,2):
            left,right=sorted(rows[i:i+2],key=lambda r:r[flag])
            assert not left[flag] and right[flag] and not left['diagnostic'] and not right['diagnostic']
            old.append(left[metric])
            new.append(right[metric])
        gains=[100*(1-y/x) for x,y in zip(old,new)]
        stats[metric]=dict(baseline_median=median(old),candidate_median=median(new),paired_drop_pct=gains,
                           median_drop_pct=median(gains),candidate_lower=sum(x>0 for x in gains))
    report[length]=stats
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
for length,stats in report.items():
    for metric,s in stats.items():
        print(length, metric, *(round(s[n],3) for n in ('baseline_median','candidate_median','median_drop_pct','candidate_lower')))
