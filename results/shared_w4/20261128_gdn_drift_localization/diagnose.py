"""Single-request smoke and timings on the fixed public W4 artifact."""
import argparse
import json
from pathlib import Path
import time

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense

from workload import CONFIG_SHA, MODEL_SHA, verified_inputs
from unpack import unpack
from torch.nn import functional as F


@torch.inference_mode()
def run(model_dir, prompt_artifact, output, gemm_backend="bn32"):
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
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,gemm_backend=gemm_backend,ordered_linears=ordered_count,tiled_linears=tiled_count,down64_linears=down64_count,qkv_tiled_linears=qkv_count,out_tiled_linears=out_count,gate_up64_linears=gate_up_count,trials=[])
    targets = [proj for module in model.modules() if isinstance(module, MLP)
               for proj in (module.gate_proj, module.up_proj, module.down_proj)]
    assert len(targets) == 192 and all(isinstance(proj, Int4Linear) for proj in targets)
    gdn_shapes = {"in_proj_qkv": (10240, 5120), "in_proj_z": (6144, 5120),
                  "out_proj": (5120, 6144)}
    gdn_targets = {}
    for name, layer in model.named_modules():
        parent, _, role = name.rpartition(".")
        if parent.endswith(".linear_attn") and role in gdn_shapes:
            assert isinstance(layer, Int4Linear) and (layer.out_features, layer.in_features) == gdn_shapes[role]
            gdn_targets[layer] = role
    assert len(gdn_targets) == 144
    applied = 0
    enabled = set()
    logits = []
    check_logits = runner._check_logits

    def collect_prefill(value):
        check_logits(value)
        if runner.check_finite:
            logits.append(value.reshape(-1, value.shape[-1])[-1].float().cpu())

    runner._check_logits = collect_prefill

    def error(base, candidate):
        base, candidate = base.float(), candidate.float()
        delta = candidate - base
        assert torch.isfinite(base).all() and torch.isfinite(candidate).all()
        return dict(max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/base.norm().clamp_min(1e-30)).item(),
                    base_l2=base.norm().item(), bitwise_equal=torch.equal(base, candidate))

    projection_stats = {}
    layer_baseline = {}
    layer_drift = {}
    shadow = True

    def shadow_hook(name):
        def record(layer, inputs, original):
            x = inputs[0]
            if not shadow or x.numel() != 128 * layer.in_features:
                return
            w = unpack(layer.qweight, layer.scale, layer.minimum)
            assert torch.equal(w, layer.dequantize().bfloat16())
            dense = F.linear(x, w)
            reference = F.linear(x.float(), w.float()).bfloat16()
            projection_stats[name] = dict(original_vs_fp32=error(reference, original),
                tensorcore_vs_fp32=error(reference, dense), tensorcore_vs_original=error(original, dense))
        return record

    def boundary_hook(name, include_state):
        def record(module, inputs, output):
            if output.numel() != 128 * output.shape[-1]:
                return
            values = {"output": output}
            if include_state:
                values["recurrent"] = inputs[1].recurrent
                values["conv"] = inputs[1].conv
            if shadow:
                layer_baseline[name] = {k: v.detach().float().cpu() for k, v in values.items()}
            else:
                layer_drift[name] = {k: error(layer_baseline[name][k], v.detach().float().cpu())
                                     for k, v in values.items()}
        return record

    for name, layer in model.named_modules():
        if layer in gdn_targets:
            layer.register_forward_hook(shadow_hook(name))
        if isinstance(layer, GatedDeltaNet) or (name.startswith("layers.") and name.count(".")==1):
            layer.register_forward_hook(boundary_hook(name, isinstance(layer, GatedDeltaNet)))

    def candidate_forward(original, layer, x, **kwargs):
        nonlocal applied
        if (layer in gdn_targets and gdn_targets[layer] not in enabled) or x.numel() != 128 * layer.in_features:
            return original(x, **kwargs)
        assert kwargs.get("raw_gemv", False) is False and layer.bias is None and x.dtype == torch.bfloat16
        result = F.linear(x.reshape(128, layer.in_features),
                          unpack(layer.qweight, layer.scale, layer.minimum))
        applied += 1
        layer.gemm_calls += 1
        return result.reshape(*x.shape[:-1], layer.out_features)

    for proj in [*targets, *gdn_targets]:
        original = proj.forward
        proj.forward = lambda x, layer=proj, fn=original, **kw: candidate_forward(fn, layer, x, **kw)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    modes = [(), tuple(gdn_shapes)]
    for index, roles in enumerate(modes):
        enabled = set(roles)
        shadow = index == 0
        logits.clear()
        applied = 0
        seq = Sequence(index,"shared W4 fixed input",prompt.copy(),max_new_tokens=20)
        runner.check_finite = True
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
        assert applied == 192 + 48 * len(roles)
        assert len(logits) == 20
        if index == 0:
            baseline_logits = list(logits)
        errors = []
        for base, candidate in zip(baseline_logits, logits):
            assert base.shape == candidate.shape
            diff = candidate.double() - base.double()
            errors.append(dict(finite=bool(torch.isfinite(base).all() and torch.isfinite(candidate).all()),
                               max_abs=diff.abs().max().item(),
                               relative_l2=(diff.norm()/base.double().norm()).item(),
                               same_argmax=base.argmax().item()==candidate.argmax().item()))
        # step() returns the CPU-visible token. The final device fence is a
        # separate measurement and can include work after token delivery.
        token_ready_ms = [(mark - start) * 1000 for mark in marks]
        result["trials"].append(dict(roles=roles, logits_by_step=errors, candidate_projections=applied, diagnostic=runner.check_finite,token_ids=seq.output_token_ids,graph=delta,
            token_ready_ms=token_ready_ms, ttft_ms=token_ready_ms[0], total_ms=token_ready_ms[-1],
            post_token_sync_ms=1000*(end-marks[-1]),
            tpot_including_first_decode_ms=(token_ready_ms[-1]-token_ready_ms[0])/19,
            tpot_steady_ms=(token_ready_ms[-1]-token_ready_ms[1])/18,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        assert len(projection_stats)==144 and len(layer_baseline)==112
        if index == 1:
            assert set(layer_drift)==set(layer_baseline)
            result["projection_stats"] = projection_stats
            result["boundary_drift"] = layer_drift
        output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--gemm-backend", choices=["bn32", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"], default="bn32")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    run(args.model,args.prompt_artifact,args.output,args.gemm_backend)
