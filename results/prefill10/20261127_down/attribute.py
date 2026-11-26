"""Classify grid-160 kernels by their predecessors in the archived single-stream trace."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

trace=Path(sys.argv[1])
assert hashlib.sha256(trace.read_bytes()).hexdigest()=='70d2d77ddf617ed9bcde225a5babadf4f5ba8da8841c5c42c70ccfd83323a3fc'
rows=sqlite3.connect(trace).execute("""
    SELECT gridX, gridY, start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL
    JOIN StringIds ON id=demangledName WHERE value LIKE '%int4_gemm_bn_kernel%'
    ORDER BY start
""").fetchall()
assert len(rows)==401 and len({r[4] for r in rows})==1
assert all(r[1]==8 for r in rows)
routes={(544,544):'mlp.down_proj',(320,192):'linear_attn.out_proj',(32,32):'self_attn.o_proj'}
groups={name:[] for name in routes.values()}
for i,(grid,_,start,end,_) in enumerate(rows):
    if grid==160:
        groups[routes[rows[i-2][0],rows[i-1][0]]].append(end-start)
assert list(map(len,groups.values()))==[64,48,16]
out={name:dict(calls=len(times),total_ns=sum(times),instance_ns=times) for name,times in groups.items()}
Path(__file__).with_name('attribution.json').write_text(json.dumps(out,indent=2)+'\n')
