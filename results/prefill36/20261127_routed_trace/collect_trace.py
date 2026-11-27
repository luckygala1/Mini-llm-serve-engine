"""Capture one warmed 128-token Prefill on the integrated GDN output route."""
import hashlib
import json
from pathlib import Path

import torch
from mini_llm.engine.hybrid_factory import build_hybrid_engine
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.engine.hybrid_model_runner import HybridModelRunner
assert hasattr(HybridModelRunner, "execute_eager_for_sampling")
from mini_llm.models.qwen3_5.model import MLP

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

runner.prefill_tail_tile = True
sample = SamplingParams(temperature=0)
def prefill(i):
    seq = Sequence(i, "128 fixed tokens", ids * 8, max_new_tokens=1)
    engine.add_request(seq)
    engine.step(sample)
    assert seq.is_finished and len(seq.output_token_ids) == 1
    assert not (seq.block_table or runner.gdn_states.seq_to_slot or engine.scheduler.block_manager.used_block_ids)
    return seq.output_token_ids

with torch.inference_mode():
    expected = prefill(10)
    torch.cuda.synchronize()
    hooks = []
    observed = []
    for name, layer in runner.model.named_modules():
        if not isinstance(layer, Int4Linear):
            continue
        def enter(module, args, name=name):
            rows = args[0].numel() // module.in_features
            observed.append(dict(name=name, n=module.out_features, k=module.in_features,
                                 rows=rows, backend=module.gemm_backend))
            torch.cuda.nvtx.range_push("projection/" + name)
        def leave(module, args, out):
            torch.cuda.nvtx.range_pop()
        hooks.extend([layer.register_forward_pre_hook(enter),layer.register_forward_hook(leave)])
    torch.cuda.cudart().cudaProfilerStart()
    actual = prefill(11)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for hook in hooks:
        hook.remove()
    assert actual == expected and len(observed) == 401
    Path("projection_manifest.json").write_text(json.dumps(dict(token_ids=actual, modules=observed,
        prompt_ids=ids*8, checkpoint_index_sha256=prompt["checkpoint_index_sha256"]),indent=2))
