"""Check pinned public weight access from the GPU development host."""
import hashlib
import json
import struct
import urllib.error
import urllib.request
from pathlib import Path

rev='f2e0cac39907e7b1ed7fdb210363dd33cc18f993'
total=17646863912
expected='edfa0b96309db8a9c098a17904c004c6f1080e189c6b717a0bfde1c18fa7179b'
report=dict(repository='abihsoro/Qwen3.8-27B-AWQ-INT4',revision=rev,attempts=[])
def part(host,a,b):
    url=f'https://{host}/{report["repository"]}/resolve/{rev}/model.safetensors?bytes={a}-{b}'
    req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=15) as res:
        assert res.status==206 and res.headers.get('Content-Range')==f'bytes {a}-{b}/{total}'
        body=res.read(b-a+2)
        assert len(body)==b-a+1
        return body
for host in ('hf-mirror.com','huggingface.co'):
    row={'host':host}
    report['attempts'].append(row)
    try:
        buf=part(host,0,215847)
        n,=struct.unpack('<Q',buf[:8])
        assert n==215840 and hashlib.sha256(buf[8:]).hexdigest()==expected
        h=json.loads(buf[8:]); key='model.layers.0.mlp.down_proj'
        hashes={}
        for suffix,length in [('weight_shape',16),('weight_packed',8704),('weight_scale',272)]:
            start=8+n+h[key+'.'+suffix]['data_offsets'][0]
            value=part(host,start,start+length-1)
            if suffix=='weight_shape':
                assert struct.unpack('<qq',value)==(5120,17408)
            hashes[suffix]=hashlib.sha256(value).hexdigest()
        row.update(verified=True,header_sha256=expected,first_row_sha256=hashes)
        break
    except Exception as exc:
        row.update(verified=False,error_type=type(exc).__name__,http_status=getattr(exc,'code',None),
                   detail=type(getattr(exc,'reason',None)).__name__)
    finally:
        Path('artifact_probe.json').write_text(json.dumps(report,indent=2)+'\n')
