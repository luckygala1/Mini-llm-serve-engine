"""Single-request smoke and timings on the fixed public W4 artifact."""
import argparse
import json
from pathlib import Path
import time

import torch
from importlib.util import module_from_spec, spec_from_file_location
from workload import sha256

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear, gemm_kernel_for_rows
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs
from unpack import unpack
from torch.nn import functional as F


@torch.inference_mode()
def run(model_dir, prompt_artifact, output, gemm_backend, variant, binary):
    spec = spec_from_file_location("gdn_narrow_unroll", binary)
    experimental = module_from_spec(spec)
    spec.loader.exec_module(experimental)
    narrow_gemm = getattr(experimental, variant)
    file, prompt = verified_inputs(model_dir, prompt_artifact)
    cfg = Qwen35Config.from_path(model_dir)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(model,file,"cuda",expected_linears=496,linear_backend="cuda",gemm_backend=gemm_backend)
    if loaded != {"packed_linears":496,"dense_parameters":355,"consumed_tensor_keys":1843}:
        raise RuntimeError(f"Incomplete public checkpoint mapping: {loaded}")
    ordered_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_bn32", "ordered_mlp_tiled", "ordered_down_tiled", "ordered_qkv_tiled", "ordered_out_tiled", "ordered_gate_up_tiled"} for m in model.modules())
    if ordered_count != (336 if gemm_backend in {"ordered_prefill","ordered_prefill_tiled","ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} else 0):
        raise RuntimeError(f"Unexpected ordered Prefill module count: {ordered_count}")
    tiled_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_mlp_tiled", "ordered_down_tiled", "ordered_gate_up_tiled"} for m in model.modules())
    if gemm_backend in {"ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) and tiled_count != 192:
        raise RuntimeError(f"Unexpected tiled MLP module count: {tiled_count}")
    down64_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_down_tiled" for m in model.modules())
    if down64_count != (64 if gemm_backend in {"ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected BM64-eligible modules: {down64_count}")
    qkv_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_qkv_tiled" for m in model.modules())
    if qkv_count != (48 if gemm_backend in {"ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled QKV modules: {qkv_count}")
    out_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_out_tiled" for m in model.modules())
    if out_count != (48 if gemm_backend in {"ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled GDN output modules: {out_count}")
    gate_up_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_gate_up_tiled" for m in model.modules())
    if gate_up_count != (128 if gemm_backend == "ordered_prefill_gate_up64" and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled gate/up modules: {gate_up_count}")
    for m in model.modules():
        if isinstance(m, MLP):
            m.prepare_stacked_gate_up()
            m.fuse_gate_up = True
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = True
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = m.fuse_gdn_norm = True
    engine = assemble_hybrid_engine(model,cfg,max_num_batched_tokens=128)
    runner = engine.model_runner
    runner.enable_decode_graph(max_blocks=10,warmup_steps=1)
    sample = SamplingParams(temperature=0)
    result = dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompt_ids=prompt,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,gemm_backend=gemm_backend,ordered_linears=ordered_count,tiled_linears=tiled_count,down64_linears=down64_count,qkv_tiled_linears=qkv_count,out_tiled_linears=out_count,gate_up64_linears=gate_up_count,experimental_sha256=sha256(binary),trials=[])
    targets = [proj for module in model.modules() if isinstance(module, MLP)
               for proj in (module.gate_proj, module.up_proj, module.down_proj)]
    assert len(targets) == 192 and all(isinstance(proj, Int4Linear) for proj in targets)
    gdn_shapes = {"in_proj_qkv": (10240, 5120), "in_proj_z": (6144, 5120),
                  "out_proj": (5120, 6144)}
    gdn_targets = []
    for name, layer in model.named_modules():
        parent, _, role = name.rpartition(".")
        if parent.endswith(".linear_attn") and role in gdn_shapes:
            assert isinstance(layer, Int4Linear) and (layer.out_features, layer.in_features) == gdn_shapes[role]
            if int(name.split(".")[1]) >= 32:
                gdn_targets.append(layer)
    assert len(gdn_targets) == 72
    gdn_targets = set(gdn_targets)
    qo = [layer for name,layer in model.named_modules()
          if name.endswith((".self_attn.q_proj", ".self_attn.o_proj"))]
    assert len(qo) == 32 and all(isinstance(layer,Int4Linear) and layer.gemm_backend=="bn32" for layer in qo)
    narrow = {layer for name,layer in model.named_modules()
              if name.endswith((".linear_attn.in_proj_a",".linear_attn.in_proj_b"))}
    assert len(narrow)==96
    assert all(isinstance(m,Int4Linear) and m.gemm_backend=="bn32" and m.group_size==128
               and (m.out_features,m.in_features)==(48,5120) for m in narrow)
    for layer in qo:
        layer.gemm_backend = "ordered_down_tiled"
    narrow_calls = 0
    applied = 0
    use_candidate = False
    logits = []
    check_logits = runner._check_logits

    def collect_prefill(value):
        check_logits(value)
        if runner.check_finite:
            logits.append(value.reshape(-1, value.shape[-1])[-1].float().cpu())

    runner._check_logits = collect_prefill

    def candidate_forward(original, layer, x, **kwargs):
        nonlocal applied, narrow_calls
        if x.numel() != 128 * layer.in_features:
            return original(x, **kwargs)
        assert kwargs.get("raw_gemv", False) is False and layer.bias is None and x.dtype == torch.bfloat16
        if layer in narrow:
            if not use_candidate:
                return original(x, **kwargs)
            result = narrow_gemm(layer.qweight,layer.scale,layer.minimum,x.reshape(128,layer.in_features),128)
            narrow_calls += 1
            layer.gemm_calls += 1
            return result.reshape(*x.shape[:-1],layer.out_features)
        result = F.linear(x.reshape(128, layer.in_features),
                          unpack(layer.qweight, layer.scale, layer.minimum))
        applied += 1
        layer.gemm_calls += 1
        return result.reshape(*x.shape[:-1], layer.out_features)

    for proj in [*targets, *gdn_targets, *narrow]:
        original = proj.forward
        proj.forward = lambda x, layer=proj, fn=original, **kw: candidate_forward(fn, layer, x, **kw)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for index in range(14):
        use_candidate = (index % 2 == 1) ^ (index >= 2 and (index - 2) // 2 % 2 == 1)
        applied = 0
        narrow_calls = 0
        assert all(gemm_kernel_for_rows(layer.gemm_backend, 128)=="ordered_bm64_bn32" for layer in qo)
        before_qo = [layer.gemm_calls for layer in qo]
        seq = Sequence(index,"shared W4 fixed input",prompt.copy(),max_new_tokens=20)
        runner.check_finite = index < 2
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine.add_request(seq)
        marks=[]
        for _ in range(20):
            engine.step(sample)
            marks.append(time.perf_counter())
        torch.cuda.synchronize()
        end=time.perf_counter()
        delta={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
        assert seq.is_finished and len(seq.output_token_ids)==20
        assert tuple(delta[k] for k in ("captures","replays","eager_fallbacks"))==(1,19,1)
        assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or
                    engine.scheduler.block_manager.used_block_ids)
        assert all(m.reference_calls==0 for m in model.modules() if isinstance(m,Int4Linear))
        assert applied == 264
        assert narrow_calls == (96 if use_candidate else 0)
        assert all(layer.gemm_calls==n+1 for layer,n in zip(qo,before_qo))
        if index == 1:
            assert len(logits) == 40
            def compare_logits(base, candidate):
                assert base.shape == candidate.shape
                delta_logits = candidate.double() - base.double()
                return dict(shape=list(base.shape),
                    finite=bool(torch.isfinite(base).all() and torch.isfinite(candidate).all()),
                    bitwise_equal=torch.equal(base,candidate), max_abs=delta_logits.abs().max().item(),
                    relative_l2=(delta_logits.norm()/base.double().norm()).item(),
                    argmax=[base.argmax().item(), candidate.argmax().item()])
            result["logits_by_step"] = [compare_logits(a,b) for a,b in zip(logits[:20],logits[20:])]
            result["prefill_logits"] = result["logits_by_step"][0]
        # step() returns the CPU-visible token. The final device fence is a
        # separate measurement and can include work after token delivery.
        token_ready_ms = [(mark - start) * 1000 for mark in marks]
        result["trials"].append(dict(candidate=use_candidate, candidate_projections=applied, narrow_variant=variant, narrow_calls=narrow_calls, diagnostic=runner.check_finite,token_ids=seq.output_token_ids,graph=delta,
            token_ready_ms=token_ready_ms, ttft_ms=token_ready_ms[0], total_ms=token_ready_ms[-1],
            post_token_sync_ms=1000*(end-marks[-1]),
            tpot_including_first_decode_ms=(token_ready_ms[-1]-token_ready_ms[0])/19,
            tpot_steady_ms=(token_ready_ms[-1]-token_ready_ms[1])/18,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--gemm-backend", choices=["bn32", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"], default="bn32")
    parser.add_argument("--variant", required=True, choices=("bm8_bn16","bm8_bn16_u4","bm8_bn16_u8","bm8_bn16_u16","bm8_bn16_u32"))
    parser.add_argument("--binary",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    run(args.model,args.prompt_artifact,args.output,args.gemm_backend,args.variant,args.binary)
