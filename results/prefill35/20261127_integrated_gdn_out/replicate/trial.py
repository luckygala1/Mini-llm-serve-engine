"""Isolated A/B with both arms using views of identical checkpoint storage."""
import time
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from mini_llm.engine.hybrid_factory import build_hybrid_engine
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.engine.hybrid_model_runner import HybridModelRunner
assert hasattr(HybridModelRunner, "execute_eager_for_sampling")
from mini_llm.models.qwen3_5.model import MLP
from mini_llm.ops.int4_linear import extension

checkpoint = Path('/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21')
prompt = torch.load('/workspace/Mini-llm-serve-engine/results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt',
                    map_location='cpu', weights_only=True)
assert prompt['checkpoint_index_sha256'] == hashlib.sha256((checkpoint/'quantized_index.json').read_bytes()).hexdigest()
ids = prompt['input_ids'][0].tolist()
assert len(ids) == 16
engine,_ = build_hybrid_engine('/workspace/models/Qwen3.8-27B', checkpoint,
                               gemm_backend='ordered_prefill_gdn_out', attention_backend='graph_paged', decode_graph=True, graph_warmup_steps=1, graph_max_blocks=10, max_num_batched_tokens=128, gemv_backend='decoder_mlp_head_vec4')
layers = [m for m in engine.model_runner.model.modules() if isinstance(m, Int4Linear)]
mlps = [m for m in engine.model_runner.model.modules() if isinstance(m, MLP)]
assert len(layers)==401 and len(mlps)==64
ordered_layers = [m for m in layers if m.gemm_backend == 'ordered_out_tiled']
assert len(ordered_layers) == 48 and sum(m.gemm_backend == "ordered_qkv_tiled" for m in layers) == 48 and sum(m.gemm_backend == "ordered_down_tiled" for m in layers) == 64 and sum(m.gemm_backend == "ordered_mlp_tiled" for m in layers) == 128 and sum(m.gemm_backend == "ordered_bn32" for m in layers) == 48 and sum(m.gemm_backend == 'bn32' for m in layers) == 65
for m in mlps:
    m.prepare_stacked_gate_up()
    m.fuse_gate_up = True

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
    seq = Sequence(length*100+index,'fixed 16-token IDs repeated',(ids*((length+15)//16))[:length],max_new_tokens=20)
    sample = SamplingParams(temperature=0)
    before = dict(runner.decode_graph_stats)
    logits = []
    runner.check_finite = False  # Both arms check all sampled logits in the diagnostic below.
    for p in ordered_layers:
        p.gemm_backend = 'ordered_out_tiled' if shared else 'ordered_bn32'
    runner.prefill_tail_tile = True
    gemms_before = [p.gemm_calls for p in layers]
    with ExitStack() as stack:
        if diagnostic:
            import mini_llm.ops.int4_linear as adapter
            from collections import Counter
            launches = Counter()
            lookup = adapter.extension
            def count_extension(kind):
                launches[kind] += 1
                return lookup(kind)
            stack.enter_context(patch.object(adapter, "extension", count_extension))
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
    if diagnostic:
        expect64 = 64 if length >= 97 else 0
        extra_out = 48 if shared and 49 <= length <= 128 else 0
        qkv = 48 if 49 <= length <= 64 or 81 <= length <= 128 else 0
        assert launches['ordered_bm64_bn32'] == expect64
        assert launches['ordered_bm32_bn32'] == (192 if length >= 49 else 0) - expect64 + qkv + extra_out
        assert launches['ordered_bn32'] + launches['ordered_bm32_bn32'] + launches['ordered_bm64_bn32'] == 336
        assert launches['bn32'] == 65
    assert all(p.gemm_calls == n + 1 for p,n in zip(layers,gemms_before))
    assert seq.is_finished and len(seq.output_token_ids)==20
    assert not(seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or engine.scheduler.block_manager.used_block_ids)
    counts = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
    assert (counts['captures'],counts['replays'],counts['eager_fallbacks'])==(1,19,1)
    assert all(layer.reference_calls == 0 for layer in layers)
    return dict(length=length,ordered_prefill=shared,dispatch=dict(launches) if diagnostic else None,gemm_calls=401,diagnostic=diagnostic,total_ms=1000*(end-start),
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
with torch.inference_mode():
    for length in (128,81,80,65,64,49,48):
        reference=None
        for i in range(14):
            candidate=bool(i%2)^bool(i>=2 and ((i-2)//2)%2)^bool(i>=2)
            row,logits=run_request(length,i,candidate,i<2)
            result['requests'].append(row)
            if i==0:
                reference=logits
                expected_ids=row['ids']
            assert row['ids']==expected_ids
            if i==1:
                errors=[metrics(a,b) for a,b in zip(reference,logits)]
                result.setdefault('step_errors',{})[length]=errors
                save()
                assert len(errors)==20 and all(m['finite'] and m['bitwise_equal'] for m in errors)
            save()
    result['passed']=True;save()
