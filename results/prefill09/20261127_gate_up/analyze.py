import json
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
def times(a,b):
    gains=[100*(1-y/x) for x,y in zip(a,b)]
    return dict(baseline_median=median(a),candidate_median=median(b),paired_drop_pct=gains,
                median_paired_drop_pct=median(gains),median_paired_ratio=median(x/y for x,y in zip(a,b)),
                candidate_faster=sum(x>0 for x in gains))
out={}
for arm in ('bf16','ordered'):
    base=root if arm=='bf16' else root/arm
    data=json.loads((base/'result.json').read_text())
    out[arm]={'projection_ms':times(*data['micro']['ms']),'max_logits_rel_l2':max(r['rel_l2'] for r in data['step_errors'])}
    if arm=='ordered':
        assert data['passed'] and len(data['requests'])==14 and all(r['bitwise_equal'] for r in data['step_errors'])
        pairs=[sorted(data['requests'][i:i+2],key=lambda r:r['shared']) for i in range(2,14,2)]
        for field in ('ttft_ms','total_ms','tpot_ms','peak_bytes'):
            out[arm][field]=times([x[field] for x,y in pairs],[y[field] for x,y in pairs])
    else:
        assert len(data['requests'])==2 and not data.get('passed') and out[arm]['max_logits_rel_l2']>0.02
(root/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
