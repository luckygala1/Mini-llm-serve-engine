"""Isolated A/B with both arms using views of identical checkpoint storage."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from benchmark_mlp_w4_engine import build_hybrid_engine, Int4Linear, request
from mini_llm.models.qwen3_5.model import MLP
from mini_llm.ops.int4_linear import extension

checkpoint = Path('/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21')
prompt = torch.load('/workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt',
                    map_location='cpu', weights_only=True)
assert prompt['checkpoint_index_sha256'] == hashlib.sha256((checkpoint/'quantized_index.json').read_bytes()).hexdigest()
ids = prompt['input_ids'][0].tolist()
assert len(ids) == 16
engine,_ = build_hybrid_engine('/workspace/models/Qwen3.8-27B', checkpoint,
                               attention_backend='graph_paged', decode_graph=True, gemv_backend='mlp_w4')
layers = [m for m in engine.model_runner.model.modules() if isinstance(m, Int4Linear)]
mlps = [m for m in engine.model_runner.model.modules() if isinstance(m, MLP)]
assert len(layers)==401 and len(mlps)==64
from mini_llm.ops import _int4_gemv_group128 as ext
vec = extension('gemv_group128_vec4')
original = MLP.forward
for m in mlps:
    gate,up = m.gate_proj,m.up_proj
    assert gate.bias is None and up.bias is None
    weights = []
    for field in ('qweight','scale','minimum'):
        t = torch.cat([getattr(gate,field),getattr(up,field)])
        a,b = t.chunk(2)
        setattr(gate,field,a)
        setattr(up,field,b)
        weights.append(t)
    m.packed_gate_up = weights
    packed, scale, minimum = weights
    m.paired_gate_up = (packed.view(34816, 5, 2, 4, 32, 2).permute(0, 1, 3, 4, 2, 5).contiguous().view_as(packed), scale, minimum)

def project(m, x, op, weights):
    if x.numel() != x.shape[-1]:
        return original(m,x)
    from mini_llm.ops.gate_up_epilogue import fused_gate_up
    y = op(*weights,x.reshape(-1).contiguous(),128)
    gate,up = y.reshape(*x.shape[:-1],-1).chunk(2,dim=-1)
    return m.down_proj(fused_gate_up(gate,up))

def baseline(m, x):
    return project(m, x, vec, m.packed_gate_up)

def alternative(m, x):
    return project(m, x, ext.int4_gemv_vec4_paired_load, m.paired_gate_up)

result = dict(checkpoint_sha256=prompt['checkpoint_index_sha256'],prompt=ids,trials=[])
expected = None
reference = None
with torch.inference_mode():
    for i in range(18):
        diagnostic = i < 2
        candidate = bool(i%2) ^ (i>=2 and ((i-2)//2)%2==1)
        with patch.object(MLP,'forward',alternative if candidate else baseline):
            row, logits = request(engine,layers,ids,i,'head_vec4_conv',diagnostic)
        row['candidate'] = candidate
        if expected is None:
            expected = row['ids']
        assert row['ids'] == expected
        if diagnostic:
            assert len(logits)==20 and all(torch.isfinite(t).all() for t in logits)
            if reference is None:
                reference = logits
            else:
                result['logits_max_abs'] = max((a-b).abs().max().item() for a,b in zip(reference,logits))
                assert result['logits_max_abs']==0
        result['trials'].append(row)
        Path('engine.json').write_text(json.dumps(result,indent=2))
