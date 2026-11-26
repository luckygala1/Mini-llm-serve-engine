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
                               attention_backend='graph_paged', decode_graph=True, graph_max_blocks=10, max_num_batched_tokens=128, gemv_backend='decoder_mlp_head_vec4')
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
from contextlib import ExitStack
from mini_llm.models.qwen3_5.model import GatedDeltaNet
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams

runner = engine.model_runner
for m in mlps:
    set_layout(m,True)
for module in runner.model.modules():
    if isinstance(module, GatedDeltaNet):
        module.fuse_decode_conv = True
    if isinstance(module, RMSNorm):
        module.fuse_decode_norm = module.fuse_gdn_norm = True

def run_request(length, index, one_warmup, diagnostic):
    runner.decode_graph_warmup_steps = 1 if one_warmup else 3
    seq = Sequence(length*100+index,'fixed 16-token IDs repeated',ids*(length//16),max_new_tokens=20)
    sample = SamplingParams(temperature=0)
    before = dict(runner.decode_graph_stats)
    logits = []
    runner.check_finite = diagnostic
    with ExitStack() as stack:
        stack.enter_context(patch.object(MLP,'forward',make_forward(True)))
        if diagnostic:
            for name in ('execute_eager','execute_graph_decode'):
                method = getattr(runner,name)
                def collect(*a,_fn=method,**kw):
                    value = _fn(*a,**kw)
                    out = value[0] if isinstance(value,tuple) else value
                    logits.append(out.reshape(-1,out.shape[-1])[-1].float().cpu().clone())
                    return value
                stack.enter_context(patch.object(runner,name,collect))
        if diagnostic:
            from mini_llm.engine.cuda_graph_runner import DecodeGraphSession
            warmups = []
            original_warmup = DecodeGraphSession._warmup_static
            def count_warmups(session):
                warmups.append(1)
                return original_warmup(session)
            stack.enter_context(patch.object(DecodeGraphSession,'_warmup_static',count_warmups))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine.add_request(seq)
        engine.step(sample)
        first = time.perf_counter()
        engine.step(sample)
        second = time.perf_counter()
        for _ in range(18):
            engine.step(sample)
        torch.cuda.synchronize()
        end = time.perf_counter()
    if diagnostic:
        assert len(warmups)==runner.decode_graph_warmup_steps
    assert seq.is_finished and len(seq.output_token_ids)==20
    assert not(seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or engine.scheduler.block_manager.used_block_ids)
    counts = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
    assert (counts['captures'],counts['replays'],counts['eager_fallbacks'])==(1,19,1)
    assert all(layer.reference_calls == 0 for layer in layers)
    return dict(length=length,one_warmup=one_warmup,warmup_steps=runner.decode_graph_warmup_steps,diagnostic=diagnostic,total_ms=1000*(end-start),
                ttft_ms=1000*(first-start),first_decode_ms=1000*(second-first),
                tpot_ms=1000*(end-second)/18,peak_bytes=torch.cuda.max_memory_allocated(),observed_warmups=len(warmups) if diagnostic else None,
                ids=seq.output_token_ids,graph=counts),logits

report = dict(prompt_unit_ids=ids,checkpoint_index_sha256=prompt['checkpoint_index_sha256'],trials=[])
with torch.inference_mode():
    for length in (64,128):
        reference = None
        for i in range(14):
            shared = bool(i%2) ^ (i>=2 and ((i-2)//2)%2==1)
            row,logits = run_request(length,i,shared,i<2)
            if i==0:
                reference = logits
                expected = row['ids']
            assert row['ids']==expected
            if i<2:
                assert len(logits)==20 and all(t.isfinite().all() for t in logits)
                error=max((a-b).abs().max().item() for a,b in zip(reference,logits))
                row['max_abs_vs_baseline']=error
                assert error==0
            report['trials'].append(row)
            Path('result.json').write_text(json.dumps(report,indent=2))
