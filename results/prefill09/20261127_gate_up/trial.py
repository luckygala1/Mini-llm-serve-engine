"""Isolated A/B with both arms using views of identical checkpoint storage."""
import time
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from ops import project, unpack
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
                               attention_backend='graph_paged', decode_graph=True, graph_warmup_steps=1, graph_max_blocks=10, max_num_batched_tokens=128, gemv_backend='decoder_mlp_head_vec4')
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

def make_forward(shared):
    def forward(m,x):
        if x.numel() != x.shape[-1]:
            if shared:
                gate, up = (project(p,x) for p in (m.gate_proj,m.up_proj))
            else:
                gate, up = m.gate_proj(x), m.up_proj(x)
            return m.down_proj(F.silu(gate)*up)
        op = ext.int4_gemv_group128_vec4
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
for module in runner.model.modules():
    if isinstance(module, GatedDeltaNet):
        module.fuse_decode_conv = True
    if isinstance(module, RMSNorm):
        module.fuse_decode_norm = module.fuse_gdn_norm = True

def run_request(length, index, shared, diagnostic):
    seq = Sequence(length*100+index,'fixed 16-token IDs repeated',ids*(length//16),max_new_tokens=20)
    sample = SamplingParams(temperature=0)
    before = dict(runner.decode_graph_stats)
    logits = []
    runner.check_finite = diagnostic
    with ExitStack() as stack:
        stack.enter_context(patch.object(MLP,'forward',make_forward(shared)))
        if diagnostic:
            for name in ('execute_eager','execute_graph_decode'):
                method = getattr(runner,name)
                def collect(*a,_fn=method,**kw):
                    value = _fn(*a,**kw)
                    out = value[0] if isinstance(value,tuple) else value
                    logits.append(out.reshape(-1,out.shape[-1])[-1].float().cpu().clone())
                    return value
                stack.enter_context(patch.object(runner,name,collect))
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
    assert seq.is_finished and len(seq.output_token_ids)==20
    assert not(seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or engine.scheduler.block_manager.used_block_ids)
    counts = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
    assert (counts['captures'],counts['replays'],counts['eager_fallbacks'])==(1,19,1)
    assert all(layer.reference_calls == 0 for layer in layers)
    return dict(length=length,shared=shared,diagnostic=diagnostic,total_ms=1000*(end-start),
                ttft_ms=1000*(first-start),first_decode_ms=1000*(second-first),
                tpot_ms=1000*(end-second)/18,peak_bytes=torch.cuda.max_memory_allocated(),
                ids=seq.output_token_ids,graph=counts),logits

import statistics
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
result = dict(prompt_ids=ids,checkpoint_index_sha256=prompt['checkpoint_index_sha256'],
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),micro={},requests=[])
def save():
    Path('result.json').write_text(json.dumps(result,indent=2))
def metrics(a,b):
    a,b=a.float(),b.float()
    delta=b-a
    return dict(finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                max_abs=delta.abs().max().item(),rel_l2=(delta.norm()/a.norm().clamp_min(1.e-30)).item(),
                bitwise_equal=torch.equal(a,b))
def capture_input(target):
    def collect(module,args):
        inputs[target]=args[0].detach().clone()
    return collect
with torch.inference_mode():
    inputs={}
    probes=[mlps[0].gate_proj,mlps[15].up_proj,mlps[32].gate_proj,mlps[63].up_proj]
    with ExitStack() as hooks:
        for j,p in enumerate(probes):
            hook=p.register_forward_pre_hook(capture_input(j)); hooks.callback(hook.remove)
        run_request(128,99,False,False)
    result['micro']['checks']=[]
    for j,p in enumerate(probes):
        x=inputs[j]
        assert x.numel()==128*5120
        wt=unpack(p)
        # Check every decoded BF16 element in blocks without a full FP32 model copy.
        for row in range(0,17408,256):
            q=p.qweight[row:row+256]
            codes=torch.stack((q&15,q>>4),dim=-1).reshape(256,-1,128).float()
            expected=(codes*p.scale[row:row+256,:,None].float()+p.minimum[row:row+256,:,None].float()).bfloat16()
            assert torch.equal(wt[row:row+256],expected.reshape(256,-1))
        del wt
        m=metrics(p(x),project(p,x))
        result['micro']['checks'].append(m);save()
        assert m['finite'] and m['rel_l2']<=0.005
    for candidate in (False,True):
        for j,p in enumerate(probes):
            _=project(p,inputs[j]) if candidate else p(inputs[j])
    torch.cuda.synchronize()
    times=[[],[]]
    for i in range(8):
        for arm in ((0,1) if i%2==0 else (1,0)):
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(3):
                for j,p in enumerate(probes):
                    y=project(p,inputs[j]) if arm else p(inputs[j])
            b.record();b.synchronize()
            times[arm].append(a.elapsed_time(b)/12)
    result['micro']['ms']=times;save()
    if statistics.median(a/b for a,b in zip(*times))<=1:
        raise RuntimeError('no operator win')
    reference=None
    for i in range(14):
        candidate=bool(i%2)^bool(i>=2 and ((i-2)//2)%2)
        row,logits=run_request(128,i,candidate,i<2)
        result['requests'].append(row)
        if i==0:
            reference=logits
            expected_ids=row['ids']
        if i==1:
            result['step_errors']=[metrics(a,b) for a,b in zip(reference,logits)]
        save()
        assert row['ids']==expected_ids
        if i==1:
            assert len(result['step_errors'])==20 and all(m['finite'] and m['rel_l2']<=0.02 for m in result['step_errors'])
    result['passed']=True;save()
