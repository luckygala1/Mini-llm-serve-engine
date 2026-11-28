"""Compare two production runners sharing the same model on one GPU."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear, gemm_kind, gemm_kernel_for_rows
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
    reuse_engine = assemble_hybrid_engine(model,cfg,max_num_batched_tokens=128)
    reuse_runner = reuse_engine.model_runner
    reuse_runner.enable_decode_graph(max_blocks=10,warmup_steps=1,reuse=True)
    sample = SamplingParams(temperature=0)
    result = dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompt_ids=prompt,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,gemm_backend=gemm_backend,ordered_linears=ordered_count,tiled_linears=tiled_count,down64_linears=down64_count,qkv_tiled_linears=qkv_count,out_tiled_linears=out_count,gate_up64_linears=gate_up_count,trials=[])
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
    narrow = {}
    for name, layer in model.named_modules():
        if name.endswith((".self_attn.q_proj", ".self_attn.o_proj")):
            layer.gemm_backend = gemm_kind("ordered_prefill_attention_qo",name,
                (layer.out_features,layer.in_features),layer.group_size)
            assert layer.gemm_backend == "ordered_qo_tiled"
        elif name.endswith((".linear_attn.in_proj_a",".linear_attn.in_proj_b")):
            assert isinstance(layer,Int4Linear) and layer.gemm_backend=="bn32"
            narrow[layer] = gemm_kind("ordered_prefill_gdn_ab",name,
                (layer.out_features,layer.in_features),layer.group_size)
    assert len(narrow)==96 and set(narrow.values())=={"ordered_gdn_ab_tiled"}
    applied = 0
    use_candidate = False
    logits = []
    def attach_logits(active_runner):
        check_logits = active_runner._check_logits

        def collect(value):
            check_logits(value)
            if active_runner.check_finite:
                logits.append(value.reshape(-1,value.shape[-1])[-1].float().cpu())

        active_runner._check_logits = collect

    attach_logits(runner)
    attach_logits(reuse_runner)

    def candidate_forward(original, layer, x, **kwargs):
        nonlocal applied
        if x.numel() != 128 * layer.in_features:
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
    for layer in narrow:
        layer.gemm_backend = narrow[layer]
    corpus = np.load("/workspace/reference/token-rush/data/quality/chunks.npz", allow_pickle=False)
    try:
        prompts = {
            "repeat128": prompt,
            "wiki97": corpus["wikitext2"].reshape(-1)[512:609].tolist(),
            "math49": corpus["math"].reshape(-1)[128:177].tolist(),
        }
    finally:
        corpus.close()
    assert tuple(map(len,prompts.values()))==(128,97,49)
    result["prompts"] = prompts

    def errors(a, b):
        assert len(a)==len(b)==20
        out = []
        for lhs,rhs in zip(a,b):
            assert lhs.shape == rhs.shape == (cfg.vocab_size,)
            finite = bool(torch.isfinite(lhs).all() and torch.isfinite(rhs).all())
            same = torch.equal(lhs,rhs)
            out.append(dict(finite=finite,bitwise_equal=same))
            assert finite and same
        return out

    def request(name, reuse, diagnostic, seed=False):
        nonlocal applied
        logits.clear()
        applied = 0
        ids = prompts[name]
        seq = Sequence(len(result["trials"]),name,ids.copy(),max_new_tokens=20)
        active_engine = reuse_engine if reuse else engine
        runner = active_engine.model_runner
        runner.check_finite = diagnostic
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        active_engine.add_request(seq)
        marks = []
        for _ in range(20):
            active_engine.step(sample)
            marks.append(time.perf_counter())
        torch.cuda.synchronize()
        delta = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
        expected_capture = not reuse or seed
        assert (delta["captures"],delta["replays"],delta["eager_fallbacks"],delta["reuses"]) == (
            int(expected_capture),19,1,int(not expected_capture))
        assert seq.is_finished and len(seq.output_token_ids)==20
        assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot
                    or active_engine.scheduler.block_manager.used_block_ids)
        assert all(m.reference_calls==0 for m in model.modules() if isinstance(m,Int4Linear))
        assert applied == (264 if len(ids)==128 else 0)
        assert len(logits)==(20 if diagnostic else 0)
        ready = [1000*(m-start) for m in marks]
        row = dict(prompt=name, reuse=reuse, diagnostic=diagnostic, seed=seed,
                   token_ids=seq.output_token_ids, graph=delta, token_ready_ms=ready,
                   ttft_ms=ready[0], first_decode_ms=ready[1]-ready[0], total_ms=ready[-1],
                   steady_tpot_ms=(ready[-1]-ready[1])/18, peak_bytes=torch.cuda.max_memory_allocated())
        result["trials"].append(row)
        output.write_text(json.dumps(result,indent=2)+"\n")
        return row,list(logits)

    try:
        request("repeat128", True, True, seed=True)
        result["diagnostics"] = {}
        for name in ("math49","wiki97","repeat128"):
            a, la = request(name, False, True)
            b, lb = request(name, True, True)
            assert a["token_ids"]==b["token_ids"]
            result["diagnostics"][name] = errors(la,lb)
        reuse_runner.clear_decode_graph_cache()
        request("repeat128", True, False, seed=True)
        for index,name in enumerate(("math49","wiki97","repeat128","math49","wiki97","repeat128")):
            pair = [request(name,reuse,False)[0] for reuse in ((False,True) if index%2==0 else (True,False))]
            assert pair[0]["token_ids"]==pair[1]["token_ids"]
        result["complete"] = True
        output.write_text(json.dumps(result,indent=2)+"\n")
    finally:
        reuse_runner.clear_decode_graph_cache()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--gemm-backend", choices=["bn32", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"], default="bn32")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    run(args.model,args.prompt_artifact,args.output,args.gemm_backend)
