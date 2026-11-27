"""Attribute actual GPU kernels through launch correlation and CPU NVTX ranges."""
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
db=sqlite3.connect('trace.sqlite')
db.row_factory=sqlite3.Row
labels={r['id']:r['value'] for r in db.execute('select id,value from StringIds')}
manifest=json.loads(Path('projection_manifest.json').read_text())
modules={m['name']:m for m in manifest['modules']}
ranges=defaultdict(list)
for r in db.execute('select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null'):
    label=r['text'] or labels.get(r['textId'],'')
    if label.startswith('projection/'):
        ranges[r['globalTid']].append((r['start'],r['end'],label.removeprefix('projection/')))
assert sum(map(len,ranges.values()))==401
kernels=[]
groups=defaultdict(list)
seen=Counter()
for r in db.execute("""select k.start,k.end,k.gridX,k.gridY,k.streamId,k.demangledName,k.correlationId,
                              a.start as cpu_start,a.globalTid
                       from CUPTI_ACTIVITY_KIND_KERNEL k left join CUPTI_ACTIVITY_KIND_RUNTIME a
                       on a.correlationId=k.correlationId order by k.start"""):
    kernel=labels[r['demangledName']]
    owner=[nm for a,b,nm in ranges[r['globalTid']] if a<=r['cpu_start']<b]
    assert len(owner)<=1
    short='other'
    if 'gemm_bn_kernel' in kernel:
        assert len(owner)==1
        name=owner[0]
        m=modules[name]
        backend=m['backend']
        bm={'ordered_mlp_tiled':32,'ordered_out_tiled':32,'ordered_qkv_tiled':32,
            'ordered_down_tiled':64,'ordered_bn32':16,'bn32':16}[backend]
        assert ('ordered_gemm_bn_kernel' in kernel)==(backend!='bn32')
        assert m['rows'] == (16 if name=='lm_head' else 128) or (name=='lm_head' and m['rows']==1)
        assert r['gridX']==(m['n']+31)//32 and r['gridY']==(m['rows']+bm-1)//bm
        short='.'.join(name.split('.')[-2:])
        seen[name]+=1
    duration=r['end']-r['start']
    groups[short].append(duration)
    kernels.append(dict(start_ns=r['start'],end_ns=r['end'],kernel=kernel,stream=r['streamId'],
                        grid=[r['gridX'],r['gridY']],module=owner[0] if owner else None,
                        group=short,correlation=r['correlationId']))
assert set(seen)==set(modules) and max(seen.values())==1
assert len(kernels)==db.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
total=sum(sum(v) for v in groups.values())
covered=0
end=0
for row in kernels:
    covered+=max(0,row['end_ns']-max(end,row['start_ns']))
    end=max(end,row['end_ns'])
span=end-kernels[0]['start_ns']
report=dict(kernels=len(kernels),gemms=sum(seen.values()),summed_gpu_ms=total/1e6,
            kernel_union_ms=covered/1e6,first_to_last_kernel_ms=span/1e6,internal_kernel_gaps_ms=(span-covered)/1e6,
            groups={k:dict(calls=len(v),ms=sum(v)/1e6,pct=100*sum(v)/total)
                    for k,v in sorted(groups.items(),key=lambda kv:-sum(kv[1]))})
Path('kernels.json').write_text(json.dumps(kernels,separators=(',',':')))
Path('breakdown.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
