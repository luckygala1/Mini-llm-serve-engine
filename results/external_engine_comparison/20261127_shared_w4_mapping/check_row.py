"""Compare a published signed W4 row with Mini's UINT4/scale/min representation."""
import hashlib
import json
from pathlib import Path
import struct
import sys

here=Path(__file__).resolve().parent
root=Path(sys.argv[1])
hashes=json.loads((here/'artifact_probe.json').read_text())['attempts'][0]['first_row_sha256']
def read(name):
    raw=(root/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==hashes[name]
    return raw
def bf16(bits):
    return struct.unpack('<f',struct.pack('<I',bits<<16))[0]
shape=struct.unpack('<qq',read('weight_shape'))
raw=read('weight_packed')
words=[v for v, in struct.iter_unpack('<I',raw)]
scales=[bf16(v) for v, in struct.iter_unpack('<H',read('weight_scale'))]
assert shape==(5120,17408) and len(words)*8==len(raw)*2==len(scales)*128==shape[1]
max_error=0
codes=set()
for k in range(shape[1]):
    signed=((words[k//8]>>(4*(k%8))) & 15)-8
    code=(raw[k//2]>>(4*(k%2))) & 15
    codes.add(code)
    s=scales[k//128];minimum=-8*s
    bits,=struct.unpack('<I',struct.pack('<f',minimum))
    assert bits & 65535 == 0
    ref=signed*s
    mini=code*s+bf16(bits>>16)
    max_error=max(max_error,abs(ref-mini))
assert max_error==0 and len(codes)==16
(here/'row_check.json').write_text(json.dumps(dict(tensor='model.layers.0.mlp.down_proj',row=0,
    shape=shape,compared_weights=shape[1],compared_groups=len(scales),distinct_codes=len(codes),
    max_absolute_weight_error=max_error,official_and_mirror_row_hashes_equal=True),indent=2)+'\n')
