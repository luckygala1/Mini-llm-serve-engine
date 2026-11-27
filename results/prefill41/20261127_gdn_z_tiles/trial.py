"""Paired CUDA-event sweep of token tiles on four real GDN z projection weights at 128 rows."""
from itertools import permutations
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
from mini_llm.models.qwen3_5.loader import local_file, read_tensor
from mini_llm.ops.int4_linear import extension

root = Path('/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21')
index = (root / 'quantized_index.json').read_bytes()
digest = hashlib.sha256(index).hexdigest()
assert digest == '11b031f8ca1654b9e93a89bcafa7ff56beffd6937293898b8984af5561fdd5b7'
entries = json.loads(index)['tensors']
sizes = [128]
functions = [extension('ordered_bn32'), extension('ordered_bm32_bn32'), extension('ordered_bm64_bn32')]
seed = 20261127
generator = torch.Generator(device='cuda').manual_seed(seed)
report = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint_sha=digest,
              activation_seed=seed, pairs=12, layers=[], cases=[])
role = 'linear_attn.in_proj_z'
names = sorted((k for k in entries if k.endswith('.' + role + '.weight')), key=lambda k:int(k.split('.layers.')[1].split('.')[0]))
assert len(names) == 48
report['weight_names'] = [names[i] for i in (0,15,32,47)]
report['layers'] = [int(k.split('.layers.')[1].split('.')[0]) for k in report['weight_names']]
weights, inputs = [], []
for name in report['weight_names']:
    meta = entries[name]
    assert meta['shape']==[6144,5120] and meta['group_size']==128
    path = local_file(root,meta['file'])
    weights.append([read_tensor(path,meta[k],'cuda') for k in ('qweight','scale','min')])
    inputs.append(torch.randn(128,meta['shape'][1],device='cuda',dtype=torch.bfloat16,generator=generator))
for rows in sizes:
    args = [(*w,x[:rows],128) for w,x in zip(weights,inputs)]
    for arg in args:
        base,bm32,bm64=[fn(*arg) for fn in functions]
        assert torch.isfinite(base).all() and torch.equal(base,bm32) and torch.equal(base,bm64), (role,rows)
    torch.cuda.synchronize()
    times = [[],[],[]]
    orders = list(permutations(range(3))) * 2
    for order in orders:
        for arm in order:
            begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            for _ in range(2):
                for arg in args:
                    functions[arm](*arg)
            end.record()
            end.synchronize()
            times[arm].append(begin.elapsed_time(end)/8)
    case = dict(rows=rows, role=role, orders=orders, finite=True, bitwise_equal=True,
                bm16_ms=times[0], bm32_ms=times[1], bm64_ms=times[2], comparisons={})
    for left,right in ((0,1),(0,2),(1,2)):
        key = f"bm{16<<left}_to_bm{16<<right}"
        reductions = [100*(1-b/a) for a,b in zip(times[left],times[right])]
        case["comparisons"][key] = dict(median_pct=median(reductions), wins=sum(x>0 for x in reductions),
                                       reductions_pct=reductions)
    report['cases'].append(case)
report['passed']=True
Path('result.json').write_text(json.dumps(report,indent=2))
