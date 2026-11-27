"""Paired CUDA-event sweep of token tiles on two real projection shapes."""
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
import prefill18_bm32
from mini_llm.models.qwen3_5.loader import local_file, read_tensor
from mini_llm.ops.int4_linear import extension

root = Path('/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21')
index = (root / 'quantized_index.json').read_bytes()
digest = hashlib.sha256(index).hexdigest()
assert digest == '11b031f8ca1654b9e93a89bcafa7ff56beffd6937293898b8984af5561fdd5b7'
entries = json.loads(index)['tensors']
sizes = [2, 8, 16, 17, 24, 32, 33, 48, 49, 64, 65, 80, 96, 112, 127, 128]
functions = [extension('ordered_bn32'), prefill18_bm32.ordered_bn32]
seed = 20261127
generator = torch.Generator(device='cuda').manual_seed(seed)
report = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint_sha=digest,
              activation_seed=seed, pairs=6, layers=[0,15,32,63], cases=[])
for role in ('gate_up','down'):
    weights = []
    inputs = []
    for i,layer in enumerate(report['layers']):
        proj = ('gate_proj' if i%2==0 else 'up_proj') if role=='gate_up' else 'down_proj'
        name = f'model.language_model.layers.{layer}.mlp.{proj}.weight'
        meta = entries[name]
        assert meta['shape']==([17408,5120] if role=='gate_up' else [5120,17408]) and meta['group_size']==128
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
            for arm in ((0,1) if pair%2==0 else (1,0)):
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                for _ in range(2):
                    for arg in args:
                        functions[arm](*arg)
                end.record()
                end.synchronize()
                times[arm].append(begin.elapsed_time(end)/8)
        reductions=[100*(1-b/a) for a,b in zip(*times)]
        case=dict(role=role,rows=rows,finite=True,bitwise_equal=True,bm16_ms=times[0],bm32_ms=times[1],
                  reduction_pct=median(reductions),wins=sum(v>0 for v in reductions))
        report['cases'].append(case)
        Path('result.json').write_text(json.dumps(report,indent=2))
        print(role,rows,round(case['reduction_pct'],2),case['wins'],flush=True)
report['passed']=True
Path('result.json').write_text(json.dumps(report,indent=2))
