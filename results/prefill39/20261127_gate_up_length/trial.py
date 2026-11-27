"""Paired CUDA-event sweep of token tiles on four real MLP gate/up weights over rows 49 through 128."""
import argparse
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
parser = argparse.ArgumentParser()
parser.add_argument('--reverse', action='store_true')
args = parser.parse_args()
reverse = args.reverse
output = Path('reverse.json' if reverse else 'forward.json')
if output.exists():
    raise FileExistsError(output)
sizes = range(128,48,-1) if reverse else range(49,129)
functions = [extension('ordered_bm32_bn32'), extension('ordered_bm64_bn32')]
seed = 20261127
generator = torch.Generator(device='cuda').manual_seed(seed)
report = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint_sha=digest,
              activation_seed=seed, reverse=reverse, pairs=6, layers=[], cases=[])
role = 'mlp.gate_up'
report['weight_names'] = []
for layer, projection in [(0,'gate'), (15,'up'), (32,'gate'), (63,'up')]:
    name, = [k for k in entries if k.endswith(f'.layers.{layer}.mlp.{projection}_proj.weight')]
    report['weight_names'].append(name)
report['layers'] = [int(k.split('.layers.')[1].split('.')[0]) for k in report['weight_names']]
weights, inputs = [], []
for name in report['weight_names']:
    meta = entries[name]
    assert meta['shape']==[17408,5120] and meta['group_size']==128
    path = local_file(root,meta['file'])
    weights.append([read_tensor(path,meta[k],'cuda') for k in ('qweight','scale','min')])
    inputs.append(torch.randn(128,meta['shape'][1],device='cuda',dtype=torch.bfloat16,generator=generator))
for rows in sizes:
    args = [(*w,x[:rows],128) for w,x in zip(weights,inputs)]
    for arg in args:
        base,new=[fn(*arg) for fn in functions]
        assert torch.isfinite(base).all() and torch.equal(base,new), (role,rows)
    torch.cuda.synchronize()
    times = [[],[]]
    for pair in range(report['pairs']):
        for arm in ((0,1) if (pair%2==0) != reverse else (1,0)):
            begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            for _ in range(2):
                for arg in args:
                    functions[arm](*arg)
            end.record()
            end.synchronize()
            times[arm].append(begin.elapsed_time(end)/8)
    reductions=[100*(1-b/a) for a,b in zip(*times)]
    case=dict(role=role,rows=rows,finite=True,bitwise_equal=True,bm32_ms=times[0],bm64_ms=times[1],
              reduction_pct=median(reductions),wins=sum(v>0 for v in reductions))
    report['cases'].append(case)
    output.write_text(json.dumps(report,indent=2))
    print(role,rows,round(case['reduction_pct'],2),case['wins'],flush=True)
report['passed']=True
output.write_text(json.dumps(report,indent=2))
