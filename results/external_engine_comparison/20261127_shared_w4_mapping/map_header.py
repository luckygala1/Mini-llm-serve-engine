"""Check every standard checkpoint key against the real model's meta parameters."""
import json
import sys
from pathlib import Path

import torch
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.attention.graph_paged import GraphPagedAttentionBackend

config, header, destination = map(Path,sys.argv[1:])
h=json.loads(header.read_text());h.pop('__metadata__',None)
with torch.device('meta'):
    model=Qwen35ForCausalLM(Qwen35Config.from_dict(json.loads(config.read_text())),GraphPagedAttentionBackend())
seen=set()
dense=packed=0
for name,p in model.named_parameters():
    disk=name if name=='lm_head.weight' else 'model.'+name
    if disk in h:
        assert tuple(h[disk]['shape'])==tuple(p.shape) and h[disk]['dtype']=='BF16',disk
        seen.add(disk);dense+=1
    else:
        assert disk.endswith('.weight')
        module=model.get_submodule(name.removesuffix('.weight'))
        assert isinstance(module,torch.nn.Linear) and module.bias is None and name!='lm_head.weight'
        n,k=p.shape
        stem=disk.removesuffix('.weight')
        for suffix,shape,dtype in [('weight_packed',[n,k//8],'I32'),('weight_scale',[n,k//128],'BF16'),('weight_shape',[2],'I64')]:
            key=stem+'.'+suffix
            assert k%128==0 and h[key]['shape']==shape and h[key]['dtype']==dtype,key
            seen.add(key)
        packed+=1
assert seen==set(h) and packed==496
destination.write_text(json.dumps(dict(packed_linears=packed,dense_parameters=dense,covered_tensor_keys=len(seen),
  total_tensor_keys=len(h),unmapped_keys=[],model_device='meta',full_weight_values_tested=False),indent=2)+'\n')
