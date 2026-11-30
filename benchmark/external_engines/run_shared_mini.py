"""Single-request smoke and timings on the fixed public W4 artifact."""
import argparse
import json
from math import ceil
from pathlib import Path
import time

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.models.qwen3_5.prefill import TENSOR_CORE_PREFILL_POLICIES, configure_tensor_core_prefill
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense

from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


@torch.inference_mode()
def run(model_dir, prompt_artifact, output, gemm_backend="bn32", *, graph_reuse=False, symmetric_vec4=False, stack_gdn_ab=False, fused_kv_gather=False, rowpair_gate_up=False, paired_down=False, paired_gate_up=False, compact_kv=False, split_attention_v=False, corpus=None, varlen_kv=False, gdn_lane_pack=False, packed_lm_head=False, stack_gdn_qkv_z=False, stack_attention_qkv=False, fuse_gdn_ab_gates=False, paged_k8=False, gdn_ab_stream=False,
        fuse_gdn_conv_pack=False, fuse_attention_decode_prepare=False, ordered_attention_stats=False,
        fuse_decode_residual_norm=False, tensor_core_prefill="off", fuse_decode_kv_write=False,
        fuse_paged_k8_gate=False, inplace_gdn_state=False):
    if rowpair_gate_up and not symmetric_vec4:
        raise ValueError("Row-paired gate/up requires --symmetric-vec4")
    if paired_down and (not symmetric_vec4 or gemm_backend != "ordered_prefill_gdn_ab"):
        raise ValueError("Paired down requires --symmetric-vec4 and --gemm-backend ordered_prefill_gdn_ab")
    if paired_gate_up and (not rowpair_gate_up or gemm_backend != "ordered_prefill_gdn_ab"):
        raise ValueError("Packed gate/up requires --rowpair-gate-up and --gemm-backend ordered_prefill_gdn_ab")
    if compact_kv and not fused_kv_gather:
        raise ValueError("Compact KV requires --fused-kv-gather")
    if split_attention_v and not compact_kv:
        raise ValueError("Attention V splitting requires --compact-kv")
    if paged_k8 and not compact_kv:
        raise ValueError("Paged K8 Attention requires --compact-kv")
    if stack_gdn_qkv_z and not gdn_lane_pack:
        raise ValueError("Stacked GDN QKV/Z requires --gdn-lane-pack")
    if ordered_attention_stats and not fuse_attention_decode_prepare:
        raise ValueError("Ordered Q/K statistics require --fuse-attention-decode-prepare")
    if fuse_decode_kv_write and not (fused_kv_gather and ordered_attention_stats):
        raise ValueError("Direct KV write requires --fused-kv-gather and --ordered-attention-stats")
    if fuse_paged_k8_gate and not (paged_k8 and ordered_attention_stats):
        raise ValueError("Fused Paged K8 gate requires --paged-attention-k8 and --ordered-attention-stats")
    if fuse_attention_decode_prepare and not stack_attention_qkv:
        raise ValueError("Fused Attention preparation requires --stack-attention-qkv")
    if fuse_gdn_conv_pack and not stack_gdn_qkv_z:
        raise ValueError("Fused GDN Conv pack requires --stack-gdn-qkv-z")
    if inplace_gdn_state and not (fuse_gdn_conv_pack and fuse_gdn_ab_gates):
        raise ValueError("In-place GDN state requires --fuse-gdn-conv-pack and --fuse-gdn-ab-gates")
    if fuse_gdn_ab_gates and not stack_gdn_ab:
        raise ValueError("Fused GDN gates require --stack-gdn-ab")
    if gdn_ab_stream and not fuse_gdn_ab_gates:
        raise ValueError("GDN dual-stream Decode requires --fuse-gdn-ab-gates")
    if varlen_kv and not fused_kv_gather:
        raise ValueError("Variable-length KV requires --fused-kv-gather")
    file, prompt = verified_inputs(model_dir, prompt_artifact)
    if corpus is not None:
        import numpy as np
        with np.load(corpus, allow_pickle=False) as data:
            token_ids = data["wikitext2"][1, 1024:3072]
            if token_ids.shape != (2048,) or not np.issubdtype(token_ids.dtype, np.integer):
                raise ValueError("Expected the 2048-token WikiText benchmark slice")
            prompt = token_ids.tolist()
        corpus_sha256 = sha256(corpus)
    else:
        corpus_sha256 = None
    cfg = Qwen35Config.from_path(model_dir)
    if fused_kv_gather:
        from mini_llm.attention.fused_gather import COMPACT_KV_MIN_BUCKET_TOKENS, FusedGatherAttention
        if (torch.cuda.get_device_capability() != (12, 0)
                or (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) != (24, 4, 256)):
            raise ValueError("Fused KV gather requires the validated Shared-W4 SM120 attention shape")
        attention = FusedGatherAttention(compact_kv=compact_kv, varlen_kv=varlen_kv,
                                         split_attention_v=split_attention_v, paged_k8=paged_k8)
    else:
        attention = GraphPagedAttentionBackend()
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, attention)
    loaded = load_linears_and_dense(model,file,"cuda",expected_linears=496,linear_backend="cuda",gemm_backend=gemm_backend,
                                 symmetric_vec4=symmetric_vec4, paired_down=paired_down, paired_gate_up=paired_gate_up, gdn_lane_pack=gdn_lane_pack, packed_lm_head=packed_lm_head)
    if loaded != {"packed_linears":496,"dense_parameters":355,"consumed_tensor_keys":1843}:
        raise RuntimeError(f"Incomplete public checkpoint mapping: {loaded}")
    head_bytes = sum(t.nbytes for t in model.lm_head.buffers()) if packed_lm_head else model.lm_head.weight.nbytes
    symmetric_count = sum(isinstance(m, Int4Linear) and m.symmetric_vec4 for m in model.modules())
    if symmetric_count != (192 if symmetric_vec4 else 0):
        raise RuntimeError(f"Unexpected symmetric Vec4 projection count: {symmetric_count}")
    paired_down_count = sum(isinstance(m, Int4Linear) and m.paired_down for m in model.modules())
    if paired_down_count != (64 if paired_down else 0):
        raise RuntimeError(f"Unexpected paired-down projection count: {paired_down_count}")
    paired_gate_up_count = sum(isinstance(m, Int4Linear) and m.paired_gate_up for m in model.modules())
    if paired_gate_up_count != (128 if paired_gate_up else 0):
        raise RuntimeError(f"Unexpected packed gate/up projection count: {paired_gate_up_count}")
    gdn_lane_count = sum(isinstance(m, Int4Linear) and m.gdn_lane_layout is not None
                         for m in model.modules())
    if gdn_lane_count != (144 if gdn_lane_pack else 0):
        raise RuntimeError(f"Unexpected lane-packed GDN projection count: {gdn_lane_count}")
    attention_qo = gemm_backend in {"ordered_prefill_attention_qo", "ordered_prefill_gdn_ab"}
    gdn_ab_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_gdn_ab_tiled" for m in model.modules())
    expected_gdn_ab = 96 if gemm_backend == "ordered_prefill_gdn_ab" and torch.cuda.get_device_capability() == (12, 0) else 0
    if gdn_ab_count != expected_gdn_ab:
        raise RuntimeError(f"Unexpected tiled GDN a/b modules: {gdn_ab_count}")
    inherited_backend = "ordered_prefill_gate_up64" if attention_qo else gemm_backend
    qo_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_qo_tiled" for m in model.modules())
    expected_qo = 32 if attention_qo and torch.cuda.get_device_capability() == (12, 0) else 0
    if qo_count != expected_qo:
        raise RuntimeError(f"Unexpected tiled Attention Q/O modules: {qo_count}")
    ordered_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_bn32", "ordered_mlp_tiled", "ordered_down_tiled", "ordered_qkv_tiled", "ordered_out_tiled", "ordered_gate_up_tiled", "ordered_qo_tiled", "ordered_gdn_ab_tiled"} for m in model.modules())
    if ordered_count != expected_qo + expected_gdn_ab + (336 if inherited_backend in {"ordered_prefill","ordered_prefill_tiled","ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} else 0):
        raise RuntimeError(f"Unexpected ordered Prefill module count: {ordered_count}")
    tiled_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_mlp_tiled", "ordered_down_tiled", "ordered_gate_up_tiled"} for m in model.modules())
    if inherited_backend in {"ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) and tiled_count != 192:
        raise RuntimeError(f"Unexpected tiled MLP module count: {tiled_count}")
    down64_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_down_tiled" for m in model.modules())
    if down64_count != (64 if inherited_backend in {"ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected BM64-eligible modules: {down64_count}")
    qkv_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_qkv_tiled" for m in model.modules())
    if qkv_count != (48 if inherited_backend in {"ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled QKV modules: {qkv_count}")
    out_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_out_tiled" for m in model.modules())
    if out_count != (48 if inherited_backend in {"ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled GDN output modules: {out_count}")
    gate_up_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_gate_up_tiled" for m in model.modules())
    if gate_up_count != (128 if inherited_backend == "ordered_prefill_gate_up64" and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled gate/up modules: {gate_up_count}")
    recurrent = None
    if inplace_gdn_state:
        from mini_llm.ops.gdn_inplace_state import load_inplace_recurrent

        recurrent = load_inplace_recurrent()
    for m in model.modules():
        if isinstance(m, MLP):
            m.prepare_stacked_gate_up(rowpair=rowpair_gate_up)
            m.fuse_gate_up = True
        if isinstance(m, PagedAttention) and stack_attention_qkv:
            m.prepare_stacked_qkv()
            m.fuse_qkv = True
            if fuse_attention_decode_prepare:
                m.prepare_fused_decode_qkv(ordered_stats=ordered_attention_stats, write_paged_kv=fuse_decode_kv_write)
                m.fuse_paged_k8_gate = fuse_paged_k8_gate
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = True
            if stack_gdn_ab:
                m.prepare_stacked_ab()
            if fuse_gdn_ab_gates:
                m.prepare_fused_ab_gates()
                m.fuse_ab_gates = True
            if stack_gdn_qkv_z:
                m.prepare_stacked_qkv_z()
                m.fuse_qkv_z = True
            if fuse_gdn_conv_pack:
                m.prepare_fused_decode_conv_pack()
                m.decode_recurrent_inplace = recurrent
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = m.fuse_gdn_norm = True
    if fuse_decode_residual_norm:
        model.prepare_fused_decode_residual_norm()
    if paired_gate_up:
        symmetric_stack_kind = "gemv_group128_vec4_paired_gate_up"
    else:
        symmetric_stack_kind = ("gemv_group128_vec4_symmetric_rowpair" if rowpair_gate_up
                                else "gemv_group128_vec4_symmetric")
    symmetric_stacks = sum(isinstance(m, MLP) and m.stacked_gemv_kernel == symmetric_stack_kind
                           for m in model.modules())
    if symmetric_stacks != (64 if symmetric_vec4 else 0):
        raise RuntimeError(f"Unexpected symmetric Vec4 gate/up stack count: {symmetric_stacks}")
    stacked_ab_count = sum(isinstance(m, GatedDeltaNet) and m.stacked_ab is not None
                           for m in model.modules())
    if stacked_ab_count != (48 if stack_gdn_ab else 0):
        raise RuntimeError(f"Unexpected stacked GDN a/b count: {stacked_ab_count}")
    stacked_qkv_z_count = sum(isinstance(m, GatedDeltaNet) and m.fuse_qkv_z
                              for m in model.modules())
    if stacked_qkv_z_count != (48 if stack_gdn_qkv_z else 0):
        raise RuntimeError(f"Unexpected stacked GDN QKV/Z count: {stacked_qkv_z_count}")
    fused_conv_pack_count = sum(isinstance(m, GatedDeltaNet) and m.decode_conv_pack is not None
                                for m in model.modules())
    if fused_conv_pack_count != (48 if fuse_gdn_conv_pack else 0):
        raise RuntimeError(f"Unexpected fused GDN Conv pack count: {fused_conv_pack_count}")
    stacked_attention_qkv_count = sum(isinstance(m, PagedAttention) and m.fuse_qkv
                                    for m in model.modules())
    if stacked_attention_qkv_count != (16 if stack_attention_qkv else 0):
        raise RuntimeError(f"Unexpected stacked Attention Q/K/V count: {stacked_attention_qkv_count}")
    fused_attention_prepare_count = sum(isinstance(m, PagedAttention) and m.prepare_decode_qkv is not None
                                        for m in model.modules())
    if fused_attention_prepare_count != (16 if fuse_attention_decode_prepare else 0):
        raise RuntimeError(f"Unexpected fused Attention prepare count: {fused_attention_prepare_count}")
    fused_gdn_gate_count = sum(isinstance(m, GatedDeltaNet) and m.fuse_ab_gates
                              for m in model.modules())
    if fused_gdn_gate_count != (48 if fuse_gdn_ab_gates else 0):
        raise RuntimeError(f"Unexpected fused GDN A/B gates count: {fused_gdn_gate_count}")
    tensor_core_count = configure_tensor_core_prefill(model, tensor_core_prefill)
    block_size, prefill_chunk, output_tokens = 16, 128, 20
    graph_blocks = max(10, ceil((len(prompt) + output_tokens - 1) / block_size))
    engine = assemble_hybrid_engine(model, cfg, block_size=block_size, num_blocks=max(64, graph_blocks),
                                    max_num_batched_tokens=prefill_chunk)
    runner = engine.model_runner
    long_decode = compact_kv and graph_blocks * block_size >= COMPACT_KV_MIN_BUCKET_TOKENS
    split_value_decode = split_attention_v and long_decode and not paged_k8
    paged_k8_decode = paged_k8 and long_decode
    runner.enable_decode_graph(max_blocks=graph_blocks, warmup_steps=1, reuse=graph_reuse,
                               gdn_ab_stream=gdn_ab_stream)
    sample = SamplingParams(temperature=0)
    result = dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompt_ids=prompt,
                  corpus_sha256=corpus_sha256,graph_blocks=graph_blocks,split_attention_v=split_attention_v,split_value_decode=split_value_decode,paged_k8=paged_k8,paged_k8_decode=paged_k8_decode,packed_lm_head=packed_lm_head,lm_head_weight_bytes=head_bytes,gdn_lane_linears=gdn_lane_count,stacked_gdn_qkv_z=stacked_qkv_z_count,stacked_attention_qkv=stacked_attention_qkv_count,fused_gdn_ab_gates=fused_gdn_gate_count,
                  gdn_ab_stream=runner.decode_graph_gdn_ab_stream, fused_gdn_conv_pack=fused_conv_pack_count,
                  fused_attention_decode_prepare=fused_attention_prepare_count,
                  ordered_attention_stats=ordered_attention_stats,
                  tensor_core_prefill=tensor_core_prefill, tensor_core_prefill_linears=tensor_core_count,
                  fused_decode_kv_write=fuse_decode_kv_write,
                  fused_paged_k8_gate=fuse_paged_k8_gate,
                  inplace_gdn_state=inplace_gdn_state,
                  fused_decode_residual_norm=model.decode_residual_norm is not None,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,gemm_backend=gemm_backend,ordered_linears=ordered_count,tiled_linears=tiled_count,down64_linears=down64_count,qkv_tiled_linears=qkv_count,out_tiled_linears=out_count,gate_up64_linears=gate_up_count,attention_qo_linears=qo_count,gdn_ab_linears=gdn_ab_count,graph_reuse=graph_reuse,symmetric_vec4_linears=symmetric_count,symmetric_vec4_stacks=symmetric_stacks,stacked_gdn_ab=stacked_ab_count,fused_kv_gather=fused_kv_gather,compact_kv=compact_kv,varlen_kv=varlen_kv,rowpair_gate_up=rowpair_gate_up,paired_down_linears=paired_down_count,paired_gate_up_linears=paired_gate_up_count,trials=[])
    for index in range(7 if graph_reuse else 6):
        seed = graph_reuse and index == 1
        seq = Sequence(index,"shared W4 fixed input",prompt.copy(),max_new_tokens=output_tokens)
        runner.check_finite = index==0
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine.add_request(seq)
        marks=[]
        while not seq.is_finished:
            if engine.step(sample)["sampled_tokens"]:
                marks.append(time.perf_counter())
        torch.cuda.synchronize()
        end=time.perf_counter()
        delta={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
        assert len(seq.output_token_ids) == len(marks) == output_tokens
        reused = int(graph_reuse and index > 1)
        assert tuple(delta[k] for k in ("captures","replays","eager_fallbacks","reuses"))==(1-reused,output_tokens-1,ceil(len(prompt)/prefill_chunk),reused)
        assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or
                    engine.scheduler.block_manager.used_block_ids)
        assert all(m.reference_calls==0 for m in model.modules() if isinstance(m,Int4Linear))
        if index:
            assert seq.output_token_ids==result["trials"][0]["token_ids"]
        # step() returns the CPU-visible token. The final device fence is a
        # separate measurement and can include work after token delivery.
        token_ready_ms = [(mark - start) * 1000 for mark in marks]
        trial = dict(diagnostic=runner.check_finite,token_ids=seq.output_token_ids,graph=delta,
            token_ready_ms=token_ready_ms, ttft_ms=token_ready_ms[0], total_ms=token_ready_ms[-1],
            post_token_sync_ms=1000*(end-marks[-1]),
            tpot_including_first_decode_ms=(token_ready_ms[-1]-token_ready_ms[0])/19,
            tpot_steady_ms=(token_ready_ms[-1]-token_ready_ms[1])/18,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if seed:
            result["graph_seed"] = trial
        else:
            result["trials"].append(trial)
        output.write_text(json.dumps(result,indent=2)+"\n")
    runner.clear_decode_graph_cache()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--gemm-backend", choices=["bn32", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64", "ordered_prefill_attention_qo", "ordered_prefill_gdn_ab"], default="bn32")
    parser.add_argument("--reuse-decode-graph", action="store_true")
    parser.add_argument("--symmetric-vec4", action="store_true")
    parser.add_argument("--stack-gdn-ab", action="store_true")
    parser.add_argument("--fused-kv-gather", action="store_true")
    parser.add_argument("--rowpair-gate-up", action="store_true")
    parser.add_argument("--paired-down", action="store_true")
    parser.add_argument("--paired-gate-up", action="store_true")
    parser.add_argument("--compact-kv", action="store_true")
    parser.add_argument("--paged-attention-k8", action="store_true", help="Use paged K8 Attention for long SM120 Decode")
    parser.add_argument("--split-attention-v", action="store_true", help="Split V into four slices in long Decode graph buckets")
    parser.add_argument("--corpus", type=Path, help="Use the 2048-token WikiText benchmark slice")
    parser.add_argument("--varlen-kv", action="store_true")
    parser.add_argument("--gdn-lane-pack", action="store_true")
    parser.add_argument("--packed-lm-head", action="store_true")
    parser.add_argument("--stack-gdn-qkv-z", action="store_true")
    parser.add_argument("--stack-attention-qkv", action="store_true")
    parser.add_argument("--fuse-gdn-ab-gates", action="store_true")
    parser.add_argument("--gdn-ab-stream", action="store_true")
    parser.add_argument("--fuse-gdn-conv-pack", action="store_true")
    parser.add_argument("--fuse-attention-decode-prepare", action="store_true")
    parser.add_argument("--ordered-attention-stats", action="store_true",
                        help="Fuse the fixed-layout Q/K mean in Shared-W4 SM120 Decode")
    parser.add_argument("--fuse-decode-residual-norm", action="store_true")
    parser.add_argument("--tensor-core-prefill", default="off", choices=TENSOR_CORE_PREFILL_POLICIES,
                        help="Opt-in one-shot INT4 unpack plus BF16 GEMM on Shared-W4 SM120")
    parser.add_argument("--fuse-decode-kv-write", action="store_true",
                        help="Write the physical BF16 KV slot in ordered Q/K preparation")
    parser.add_argument("--fuse-paged-k8-gate", action="store_true",
                        help="Apply the BF16 gate in the Paged K8 tile reduction")
    parser.add_argument("--inplace-gdn-state", action="store_true",
                        help="Store the reviewed FLA recurrent state in its input buffer")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    if args.tensor_core_prefill != "off":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    run(args.model,args.prompt_artifact,args.output,args.gemm_backend,graph_reuse=args.reuse_decode_graph, symmetric_vec4=args.symmetric_vec4, stack_gdn_ab=args.stack_gdn_ab, fused_kv_gather=args.fused_kv_gather, rowpair_gate_up=args.rowpair_gate_up, paired_down=args.paired_down, paired_gate_up=args.paired_gate_up, compact_kv=args.compact_kv, split_attention_v=args.split_attention_v, corpus=args.corpus, varlen_kv=args.varlen_kv, gdn_lane_pack=args.gdn_lane_pack, packed_lm_head=args.packed_lm_head, stack_gdn_qkv_z=args.stack_gdn_qkv_z, stack_attention_qkv=args.stack_attention_qkv, fuse_gdn_ab_gates=args.fuse_gdn_ab_gates, paged_k8=args.paged_attention_k8, gdn_ab_stream=args.gdn_ab_stream, fuse_gdn_conv_pack=args.fuse_gdn_conv_pack,
        fuse_attention_decode_prepare=args.fuse_attention_decode_prepare,
        ordered_attention_stats=args.ordered_attention_stats,
        fuse_decode_residual_norm=args.fuse_decode_residual_norm, tensor_core_prefill=args.tensor_core_prefill,
        fuse_decode_kv_write=args.fuse_decode_kv_write, fuse_paged_k8_gate=args.fuse_paged_k8_gate,
        inplace_gdn_state=args.inplace_gdn_state)
