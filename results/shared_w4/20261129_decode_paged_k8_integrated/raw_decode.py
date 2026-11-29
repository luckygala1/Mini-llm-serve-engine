"""Single request, shared INT4 weights, CPU-visible steady raw decode."""
import argparse
import hashlib
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

import numpy as np
import torch

from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs

NEW_TOKENS = 256
FIRST, LAST = 33, 240
CONTEXTS = (128, 2048)


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def metrics(timestamps):
    assert len(timestamps) == NEW_TOKENS
    assert timestamps == sorted(timestamps)
    samples = [(b-a)/1e6 for a,b in zip(timestamps[FIRST-1:LAST-1], timestamps[FIRST:LAST])]
    tpot = fmean(samples)
    assert tpot > 0
    return dict(tpot_ms=tpot, tok_per_s=1000/tpot, median_step_ms=median(samples),
                p90_step_ms=sorted(samples)[ceil(.9*len(samples))-1],
                steady_steps=len(samples))


def run_mini(args, weights, prompts, report):
    from mini_llm.attention.fused_gather import FusedGatherAttention
    from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
    from mini_llm.engine.sequence import Sequence
    from mini_llm.models.qwen3_5.config import Qwen35Config
    from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
    from mini_llm.models.qwen3_5.ops import RMSNorm
    from mini_llm.ops.int4_linear import Int4Linear
    from mini_llm.sampling_params import SamplingParams
    from shared_w4 import load_linears_and_dense

    fuse_gdn_conv_pack = getattr(args, "fuse_gdn_conv_pack", False)
    fuse_attention_decode_prepare = getattr(args, "fuse_attention_decode_prepare", False)
    ordered_attention_stats = getattr(args, "ordered_attention_stats", False)
    if ordered_attention_stats and not fuse_attention_decode_prepare:
        raise ValueError("Ordered Q/K statistics require --fuse-attention-decode-prepare")
    fuse_decode_residual_norm = getattr(args, "fuse_decode_residual_norm", False)
    config = Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, FusedGatherAttention(
            compact_kv=True, varlen_kv=True, paged_k8=True))
    loaded = load_linears_and_dense(model, weights, "cuda", expected_linears=496,
        linear_backend="cuda", gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True, paired_down=True, paired_gate_up=True,
        gdn_lane_pack=args.gdn_lane_pack, packed_lm_head=args.packed_lm_head)
    assert loaded == dict(packed_linears=496, dense_parameters=355, consumed_tensor_keys=1843)
    packed_bytes = sum(m.qweight.untyped_storage().nbytes() for m in model.modules()
                       if isinstance(m, Int4Linear))
    head = model.lm_head
    head_bytes = sum(t.nbytes for t in head.buffers()) if args.packed_lm_head else head.weight.nbytes
    head_report = dict(bytes=head_bytes, packed=args.packed_lm_head, unpack_ms=[])
    if args.packed_lm_head:
        assert not list(head.parameters())
        from safetensors import safe_open
        with safe_open(str(weights),framework="pt",device="cpu") as f:
            original = f.get_tensor("lm_head.weight").view(torch.int16)
            expanded = head.unpack().view(torch.int16)
            for row_start in range(0, original.shape[0], 1024):
                assert torch.equal(original[row_start:row_start + 1024],
                                   expanded[row_start:row_start + 1024].cpu())
        del original, expanded
        head_report["bitwise_weight_reconstruction"]=True
        for _ in range(5):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            output = head.unpack()
            end.record()
            end.synchronize()
            head_report["unpack_ms"].append(start.elapsed_time(end))
            del output
        torch.cuda.empty_cache()
        print("FULL_LM_HEAD_BITWISE_VERIFIED",head_report,flush=True)
    routes = {}
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
            module.prepare_stacked_qkv_z()
            module.fuse_qkv_z = True
            if fuse_gdn_conv_pack:
                module.prepare_fused_decode_conv_pack()
            module.prepare_fused_ab_gates()
            module.fuse_ab_gates = args.fuse_gdn_ab_gates
        if isinstance(module, PagedAttention):
            module.prepare_stacked_qkv()
            module.fuse_qkv = True
            if fuse_attention_decode_prepare:
                module.prepare_fused_decode_qkv(ordered_stats=ordered_attention_stats)
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
        if isinstance(module, Int4Linear):
            kind = module.decode_gemv_kind()
            routes[kind] = routes.get(kind, 0) + 1
    if fuse_decode_residual_norm:
        model.prepare_fused_decode_residual_norm()
    assert routes["gemv_group128_vec4_paired_down"] == 64 and routes["gemv_group128_vec4_paired_gate_up"] == 128, routes
    assert routes.get("gemv_group128_gdn_lane", 0) == (48 if args.gdn_lane_pack else 0)
    assert routes.get("gemv_group128_gdn_lane_pair", 0) == (96 if args.gdn_lane_pack else 0)
    report.update(attention='paged_k8_sm120', head=head_report, packed_bytes=packed_bytes, resident_after_load=torch.cuda.memory_allocated(),
                  gdn_lane_pack=args.gdn_lane_pack, fuse_gdn_ab_gates=args.fuse_gdn_ab_gates, loaded=loaded, gemv_routes=routes, fused_conv=True, graph_window=args.window,
                  gdn_ab_stream=args.gdn_ab_stream, fused_gdn_conv_pack=fuse_gdn_conv_pack,
                  fused_attention_decode_prepare=fuse_attention_decode_prepare,
                  ordered_attention_stats=ordered_attention_stats,
                  fused_decode_residual_norm=fuse_decode_residual_norm,
                  kv_dtype="bfloat16", fused_kv_gather=True, split_attention_v=False, paged_k8=True, varlen_kv_max_bucket_tokens=384, stacked_gdn_ab=48, symmetric_vec4=True, paired_down=64, paired_gate_up=128)
    block_size = 16
    params = SamplingParams(temperature=0)
    pos = 0
    diagnostic_outputs = {}

    for name, ids in prompts.items():
        blocks = ceil((len(ids)+NEW_TOKENS-1)/block_size)
        engine = assemble_hybrid_engine(model, config, block_size=block_size,
                                        num_blocks=blocks, max_num_batched_tokens=128)
        runner = engine.model_runner
        runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, max_window_steps=args.window, reuse=True,
                                   gdn_ab_stream=args.gdn_ab_stream)

        def request(count, diagnostic, profile=False):
            nonlocal pos
            runner.check_finite = diagnostic
            seq = Sequence(pos, name, ids.copy(), max_new_tokens=count)
            pos += 1
            before = runner.decode_graph_stats.copy()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter_ns()
            engine.add_request(seq)
            stamps = []
            while not seq.is_finished:
                already = len(seq.output_token_ids)
                if profile and already == FIRST:
                    torch.cuda.cudart().cudaProfilerStart()
                if args.window == 1:
                    next_ids = list(engine.step(params)["sampled_tokens"].values())
                else:
                    # Keep benchmark boundaries aligned exactly even if readback is grouped.
                    limit = min([args.window]+[n-already for n in (FIRST, LAST) if n > already])
                    next_ids = engine.step_decode_window(params, max_steps=limit)["sampled_token_lists"].get(seq.seq_id, [])
                stamps.extend([perf_counter_ns()] * len(next_ids))
                if profile and len(seq.output_token_ids) == FIRST+32:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
            graph = {k: v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert len(stamps) == count and graph["replays"] == count-1
            assert graph["discarded_tokens"] == 0
            assert graph["eager_fallbacks"] == ceil(len(ids)/128), graph
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
            torch.cuda.synchronize()
            return dict(token_ids=seq.output_token_ids, timestamps_ns=[t-start for t in stamps],
                        ttft_ms=(stamps[0]-start)/1e6, graph=graph,
                        peak_bytes=torch.cuda.max_memory_allocated())

        try:
            hashes = []
            outputs = []
            check = runner._check_logits

            def check_and_hash(logits):
                check(logits)
                data = logits.reshape(-1, config.vocab_size)[-1].contiguous().cpu().view(torch.uint8)
                hashes.append(hashlib.sha256(data.numpy().tobytes()).hexdigest())
                outputs.append(data.view(logits.dtype))

            runner._check_logits = check_and_hash
            try:
                diagnostic = request(40, True)
            finally:
                runner._check_logits = check
            assert len(hashes) == ceil(len(ids)/128) + 39, len(hashes)
            diagnostic_outputs[name] = torch.stack(outputs)
            diagnostic["prefill_and_decode_last_row_logit_sha256"] = hashes
            runner.clear_decode_graph_cache()
            warm = request(40, False)
            assert diagnostic["token_ids"] == warm["token_ids"]
            assert diagnostic["graph"]["captures"] == warm["graph"]["captures"] == 1
            case = dict(diagnostic=diagnostic, graph_seed=warm, graph_blocks=blocks, trials=[])
            report["cases"][name] = case
            for i in range(1 if args.profile else args.repetitions):
                result = request(NEW_TOKENS, False, profile=args.profile)
                assert result["graph"]["captures"] == 0 and result["graph"]["reuses"] == 1
                assert result["token_ids"][:40] == warm["token_ids"]
                if i:
                    assert result["token_ids"] == case["trials"][0]["token_ids"]
                result.update(metrics(result["timestamps_ns"]))
                case["trials"].append(result)
                print(f"MINI_TRIAL {name} repetition={i+1} tpot={result['tpot_ms']:.4f}", flush=True)
                save(args.output, report)
        finally:
            runner.clear_decode_graph_cache()

    if args.diagnostic_output:
        assert not args.diagnostic_output.exists()
        torch.save(diagnostic_outputs,args.diagnostic_output)


def run_vllm(args, prompts, report):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    max_len = max(map(len, prompts.values())) + NEW_TOKENS
    llm = LLM(model=str(args.model), dtype="bfloat16", max_model_len=max_len, max_num_seqs=1,
              enable_prefix_caching=False, skip_tokenizer_init=True, disable_log_stats=True)
    engine = llm.llm_engine
    params = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True,
                            detokenize=False, output_kind=RequestOutputKind.DELTA)
    report.update(version=version("vllm"), kv_dtype="bfloat16")

    for name, ids in prompts.items():
        case = dict(trials=[])
        report["cases"][name] = case
        for i in range(args.repetitions+1):
            tokens, timestamps = [], []
            start = perf_counter_ns()
            engine.add_request(f"{name}-{i}", {"prompt_token_ids": ids}, params)
            while engine.has_unfinished_requests():
                for output in engine.step():
                    assert output.request_id == f"{name}-{i}"
                    new = list(output.outputs[0].token_ids)
                    assert len(new) <= 1, f"Unexpected output coalescing: {len(new)}"
                    tokens.extend(new)
                    timestamps.extend([perf_counter_ns()-start] * len(new))
            assert len(tokens) == NEW_TOKENS
            result = dict(token_ids=tokens, timestamps_ns=timestamps, ttft_ms=timestamps[0]/1e6,
                          **metrics(timestamps))
            if not i:
                case["warmup"] = result
            else:
                assert tokens == case["warmup"]["token_ids"]
                case["trials"].append(result)
                print(f"VLLM_TRIAL {name} repetition={i} tpot={result['tpot_ms']:.4f}", flush=True)
            save(args.output, report)


def main(args):
    torch.set_num_threads(4)
    weights, short = verified_inputs(args.model, args.prompt_artifact)
    if args.history:
        history = json.loads(args.history.read_text())
        assert history["model_sha256"] == MODEL_SHA and history["config_sha256"] == CONFIG_SHA
        assert history["prompts"]["repeat128"] == short
        long = history["prompts"]["wiki2048"]
        corpus_sha = history["corpus_sha256"]
    else:
        with np.load(args.corpus, allow_pickle=False) as data:
            long = data["wikitext2"][1, 1024:3072].tolist()
        corpus_sha = sha256(args.corpus)
    assert len(short) == CONTEXTS[0] and len(long) == CONTEXTS[1]
    prompts = {"repeat128": short, "wiki2048": long}
    if args.profile:
        assert args.engine == "mini" and args.window == 1
        prompts = {args.profile_case: prompts[args.profile_case]}
    report = dict(engine=args.engine, complete=False, profile=args.profile, model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, corpus_sha256=corpus_sha,
                  prompts=prompts, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  timed_output_boundary=[FIRST, LAST], cases={})
    if args.engine == "mini":
        run_mini(args, weights, prompts, report)
    else:
        run_vllm(args, prompts, report)
    report["complete"] = True
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("mini", "vllm"))
    for name in ("model", "prompt-artifact", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--corpus",type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-case", choices=("repeat128", "wiki2048"), default="wiki2048")
    parser.add_argument("--packed-lm-head", action="store_true")
    parser.add_argument("--diagnostic-output", type=Path)
    parser.add_argument("--gdn-lane-pack", action="store_true")
    parser.add_argument("--fuse-gdn-ab-gates", action="store_true")
    parser.add_argument("--gdn-ab-stream", action="store_true")
    parser.add_argument("--fuse-gdn-conv-pack", action="store_true")
    parser.add_argument("--fuse-attention-decode-prepare", action="store_true")
    parser.add_argument("--ordered-attention-stats", action="store_true")
    parser.add_argument("--fuse-decode-residual-norm", action="store_true")
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    assert bool(args.corpus) != bool(args.history)
    assert args.repetitions > 0 and args.window > 0 and not args.output.exists()
    if args.fuse_gdn_conv_pack and (args.engine != "mini" or not args.gdn_lane_pack):
        parser.error("--fuse-gdn-conv-pack requires Mini with --gdn-lane-pack")
    if args.ordered_attention_stats and (args.engine != "mini" or not args.fuse_attention_decode_prepare):
        parser.error("--ordered-attention-stats requires Mini with --fuse-attention-decode-prepare")
    if args.fuse_attention_decode_prepare and args.engine != "mini":
        parser.error("--fuse-attention-decode-prepare requires Mini")
    if args.fuse_decode_residual_norm and args.engine != "mini":
        parser.error("--fuse-decode-residual-norm requires Mini")
    with torch.inference_mode():
        main(args)
