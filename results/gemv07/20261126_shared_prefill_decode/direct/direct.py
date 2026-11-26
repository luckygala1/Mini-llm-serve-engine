"""Isolated A/B with both arms using views of identical checkpoint storage."""
import time
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from build_probe import paired_bn32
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
from mini_llm.ops.gate_up_epilogue import fused_gate_up

def prepare(m):
    projections = (m.gate_proj, m.up_proj)
    assert all(p.bias is None and p.gemm_backend == 'bn32' for p in projections)
    weights = [torch.cat([getattr(p, field) for p in projections])
               for field in ('qweight', 'scale', 'minimum')]
    for field, t in zip(('qweight','scale','minimum'), weights):
        for p, part in zip(projections, t.chunk(2)):
            setattr(p, field, part)
    packed, scale, minimum = weights
    m.decode_weights = (packed, scale, minimum)

def set_layout(m, shared):
    current, scale, minimum = m.decode_weights
    if m.shared_layout != shared:
        if shared:
            current = current.view(34816,5,2,4,32,2).permute(0,1,3,4,2,5).contiguous().view_as(current)
        else:
            current = current.view(34816,5,4,32,2,2).permute(0,1,4,2,3,5).contiguous().view_as(current)
    m.decode_weights = (current, scale, minimum)
    m.gate_proj.qweight, m.up_proj.qweight = current.chunk(2)
    m.shared_layout = shared
    assert all(p.qweight.untyped_storage().data_ptr() == current.untyped_storage().data_ptr()
               for p in (m.gate_proj,m.up_proj))

def shared_projection(p, x):
    flat = x.reshape(-1,5120).contiguous()
    y = paired_bn32(p.qweight,p.scale,p.minimum,flat,128)
    return y.reshape(*x.shape[:-1],17408)

def make_forward(shared):
    def forward(m,x):
        if x.numel() != x.shape[-1]:
            if shared:
                gate, up = (shared_projection(p,x) for p in (m.gate_proj,m.up_proj))
            else:
                gate, up = m.gate_proj(x), m.up_proj(x)
            return m.down_proj(F.silu(gate)*up)
        op = ext.int4_gemv_vec4_paired_load if shared else ext.int4_gemv_group128_vec4
        y = op(*m.decode_weights,x.reshape(-1).contiguous(),128)
        gate,up = y.reshape(*x.shape[:-1],-1).chunk(2,dim=-1)
        return m.down_proj(fused_gate_up(gate,up))
    return forward

for m in mlps:
    prepare(m)
    m.shared_layout = False
reference = None
result = dict(checkpoint_index_sha256=prompt['checkpoint_index_sha256'],prompt=ids,trials=[])
with torch.inference_mode():
    for i in range(18):
        shared = bool(i%2) ^ (i>=2 and ((i-2)//2)%2==1)
        torch.cuda.reset_peak_memory_stats()
        for m in mlps:
            set_layout(m,shared)
        torch.cuda.synchronize()
        layout_peak = torch.cuda.max_memory_allocated()
        idle = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        original_step = engine.step
        prefill = []
        def timed_first(*args,**kwargs):
            start = time.perf_counter()
            output = original_step(*args,**kwargs)
            torch.cuda.synchronize()
            prefill.append((time.perf_counter()-start)*1000)
            engine.step = original_step
            return output
        with patch.object(MLP,'forward',make_forward(shared)), patch.object(engine,'step',timed_first):
            row,logits = request(engine,layers,ids,i,'head_vec4_conv',i<2)
        row.update(shared=shared, layout_peak_bytes=layout_peak, idle_allocated_bytes=idle,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   prefill_engine_step_ms=prefill[0])
        assert len(prefill)==1
        if i==0:
            reference=logits
        if i<2:
            assert len(logits)==20 and all(t.isfinite().all() for t in logits)
            row['max_abs_vs_vec4']=max((x-y).abs().max().item() for x,y in zip(logits,reference))
            assert row['max_abs_vs_vec4']==0
        if result['trials']:
            assert row['ids']==result['trials'][0]['ids']
        result['trials'].append(row)
        Path('result.json').write_text(json.dumps(result,indent=2))
