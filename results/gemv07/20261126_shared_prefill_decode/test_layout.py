"""Read-only cross-check of logical weights at tile and round-pair boundaries."""
import json
from pathlib import Path

import torch
from build_probe import paired_bn32
from mini_llm.ops.int4_linear import extension

torch.manual_seed(2707)
baseline = extension('bn32')
results = []
for rows, columns in [(31,1024),(33,2048),(67,5120)]:
    params = dict(device='cuda',dtype=torch.bfloat16)
    weight = torch.randint(256,(rows,columns//2),device='cuda',dtype=torch.uint8)
    paired = weight.view(rows,-1,2,4,32,2).permute(0,1,3,4,2,5).contiguous().view_as(weight)
    scale = torch.rand(rows,columns//128,**params)
    minimum = torch.randn(rows,columns//128,**params)
    for tokens in (2,15,16,17,33):
        x = torch.randn(tokens,columns,**params)
        expected = baseline(weight,scale,minimum,x,128)
        actual = paired_bn32(paired,scale,minimum,x,128)
        assert torch.isfinite(actual).all() and torch.equal(actual,expected)
        results.append(dict(n=rows,k=columns,t=tokens,max_absolute_error=float((actual-expected).abs().max())))
Path('tile_tests.json').write_text(json.dumps(results,indent=2)+'\n')
