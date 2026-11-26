import json
import statistics
from pathlib import Path
import sys

root = Path(sys.argv[1])
original = sys.argv[2]
data = json.loads((root / 'result.json').read_text())
rows = data['trials']
assert len(rows) == 18
for row in rows:
    assert len(row['ids']) == 20 and row['ids'] == rows[0]['ids']
    assert row['released'] and row['graph']['captures'] == 1
    assert row['graph']['replays'] == 19 and row['graph']['eager_fallbacks'] == 1
assert rows[0]['max_abs_vs_'+original] == rows[1]['max_abs_vs_'+original] == 0
metrics = {}
for field in ('prefill_engine_step_ms','steady_tpot_ms','idle_allocated_bytes','peak_allocated_bytes'):
    dual, shared = [], []
    for offset in range(2, len(rows), 2):
        old, new = sorted(rows[offset:offset + 2], key=lambda row: row['shared'])
        assert not old['shared'] and new['shared']
        dual.append(old[field])
        shared.append(new[field])
    drops = [100 * (1 - new / old) for old, new in zip(dual, shared)]
    metrics[field] = dict(baseline_median=statistics.median(dual),shared_median=statistics.median(shared),
                          paired_drop_pct=drops,median_drop_pct=statistics.median(drops),
                          shared_lower=sum(d>0 for d in drops),
                          median_absolute_reduction=statistics.median(x-y for x,y in zip(dual,shared)))
(root / 'comparison.json').write_text(json.dumps(metrics,indent=2)+'\n')
for field,value in metrics.items():
    print(field,value)
