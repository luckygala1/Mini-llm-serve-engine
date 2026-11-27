import json
from pathlib import Path

base = json.loads(Path('result.json').read_text())
interior = json.loads(Path('interior_result.json').read_text())
assert base['passed'] and interior['passed']
assert all(base[k] == interior[k] for k in ('checkpoint_sha','gpu','torch','pairs','activation_seed','layers'))
reports = {}
for role in ('gate_up', 'down'):
    cases = [c for r in (base, interior) for c in r['cases'] if c['role'] == role]
    by_length = {c['rows']: c for c in cases}
    expected = set(range(49,129)) | {2,8,16,17,24,32,33,48}
    assert len(by_length) == len(cases) and by_length.keys() == expected
    assert all(c['finite'] and c['bitwise_equal'] and len(c['bm16_ms']) == len(c['bm32_ms']) == 6 for c in cases)
    long = [by_length[n] for n in range(49,129)]
    reports[role] = dict(count=len(cases), long_length_count=len(long),
                         long_positive=sum(c['reduction_pct']>0 for c in long),
                         long_all_pairs_faster=sum(c['wins']==6 for c in long),
                         long_min_pct=min(c['reduction_pct'] for c in long),
                         long_max_pct=max(c['reduction_pct'] for c in long),
                         nonpositive_rows=[c['rows'] for c in long if c['reduction_pct'] <= 0],
                         lengths_below_3pct=[c['rows'] for c in long if c['reduction_pct'] < 3])
print(json.dumps(reports,indent=2))
