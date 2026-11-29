"""Paired 27B steady Decode with isolated fixed MLP GEMV schedules."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from importlib.util import module_from_spec, spec_from_file_location
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops import int4_linear
from mini_llm.sampling_params import SamplingParams
from raw_decode import metrics, save, NEW_TOKENS
from shared_w4 import load_linears_and_dense
from workload import MODEL_SHA, CONFIG_SHA, sha256, verified_inputs


def selected_operators(probe, ext):
    variants = {
        "gate_up": {"groups2": ext.gate_groups_2, "groups5": ext.gate_groups_5},
        "down": {"pairs1": ext.down_pairs_1, "pairs2": ext.down_pairs_2},
    }
    result = {}
    for shape, options in variants.items():
        case = probe["cases"][shape]
        eligible = {}
        for name, op in options.items():
            rows = case["accuracy"][name]
            if (len(rows) == 18 and all(row["fp32_bitwise_equal"] for row in rows)
                    and case["changed_input"][name]["fp32_bitwise_equal"]
                    and case["wins"][name] >= 10
                    and case["paired_median_drop_pct"][name] >= 2.0):
                eligible[name] = op
        if eligible:
            best = max(eligible, key=case["paired_median_drop_pct"].__getitem__)
            result[shape] = best, eligible[best]
    return result


def main(args):
    path,_ = verified_inputs(args.model,args.prompt_artifact)
    old = json.loads(args.baseline.read_text())
    probe = json.loads(args.probe.read_text())
    assert old["complete"] and old["split_attention_v"] and probe["complete"]
    assert old["model_sha256"] == probe["model_sha256"] == MODEL_SHA and old["config_sha256"] == CONFIG_SHA
    assert probe["candidate_so_sha256"] == sha256(args.extension)
    spec = spec_from_file_location("mlp_schedule_probe", args.extension)
    ext = module_from_spec(spec)
    spec.loader.exec_module(ext)
    selected_ops = selected_operators(probe, ext)
    assert selected_ops, "No candidate warranted whole-model testing"
    prompts = old["prompts"]
    cfg = Qwen35Config.from_path(args.model)
    attention = FusedGatherAttention(compact_kv=True, varlen_kv=True, split_attention_v=True)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, attention)
    loaded = load_linears_and_dense(model, path, "cuda", expected_linears=496, linear_backend="cuda",
                                    gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True,
                                    paired_down=True, paired_gate_up=True, gdn_lane_pack=True, packed_lm_head=True)
    assert loaded == old["loaded"]
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
            module.prepare_stacked_qkv_z()
            module.fuse_qkv_z = True
            module.prepare_fused_ab_gates()
            module.fuse_ab_gates = True
        if isinstance(module, PagedAttention):
            module.prepare_stacked_qkv()
            module.fuse_qkv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    params = SamplingParams(temperature=0)
    original = int4_linear.extension
    active = False
    counts = dict(gate_up=0, down=0)

    def choose(kind):
        substitute = {
            "gemv_group128_vec4_paired_gate_up": "gate_up",
            "gemv_group128_vec4_paired_down": "down",
        }.get(kind)
        fallback = original(kind)
        if not active or substitute not in selected_ops:
            return fallback

        def call(weights, scales, minimum, x, group):
            shape = (34816, 5120) if substitute == "gate_up" else (5120, 17408)
            if (weights.shape[0], x.numel()) != shape:
                return fallback(weights, scales, minimum, x, group)
            counts[substitute] += 1
            return selected_ops[substitute][1](weights, scales, minimum, x, group)

        return call

    int4_linear.extension = choose

    def capture_rows(runner):
        execute = runner.execute_graph_decode
        rows = []

        def wrap(batch,sampling_params=None):
            logits,tokens = execute(batch,sampling_params)
            rows.append(logits.reshape(-1,cfg.vocab_size)[-1].contiguous().cpu())
            return logits,tokens

        runner.execute_graph_decode = wrap
        return rows,execute

    report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  prompts=prompts, loaded=loaded, candidate={key:value[0] for key,value in selected_ops.items()},
                  candidate_so_sha256=probe["candidate_so_sha256"],
                  production_so_sha256=probe["production_so_sha256"], complete=False, cases={},
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  timed_output_boundary=old["timed_output_boundary"], fused_gdn_ab_gates=True, packed_lm_head=True)
    seq_id = 0
    for name,ids in prompts.items():
        expected = old["cases"][name]["trials"][0]["token_ids"]
        generated = 40
        blocks=ceil((len(ids)+NEW_TOKENS-1)/16)
        engines=[assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
                 for _ in range(2)]
        for engine in engines:
            engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)

        def request(selected,count,diagnostic=False,seed=False):
            nonlocal seq_id, active
            active = bool(selected)
            starting_calls = counts.copy()
            engine = engines[selected]
            runner=engine.model_runner
            rows,execute=capture_rows(runner) if diagnostic else ([],runner.execute_graph_decode)
            seq=Sequence(seq_id,name,ids.copy(),max_new_tokens=count)
            seq_id+=1
            before=runner.decode_graph_stats.copy()
            torch.cuda.synchronize()
            start=perf_counter_ns()
            engine.add_request(seq)
            stamps=[]
            try:
                while not seq.is_finished:
                    outputs=engine.step(params)["sampled_tokens"]
                    stamps.extend([perf_counter_ns()-start]*len(outputs))
            finally:
                runner.execute_graph_decode=execute
            torch.cuda.synchronize()
            assert len(stamps)==count
            if not diagnostic:
                assert seq.output_token_ids == expected[:count]
            stats={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert [stats[k] for k in ("captures","reuses","replays","eager_fallbacks")]==[
                int(seed),int(not seed),count-1,ceil(len(ids)/128)]
            assert stats["discarded_tokens"] == 0
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m,int4_linear.Int4Linear))
            dispatches = {key:value-starting_calls[key] for key,value in counts.items()}
            for key, value in dispatches.items():
                assert (value >= 64 and value % 64 == 0) if selected and seed and key in report["candidate"] else value == 0
            return dict(candidate=bool(selected), token_ids=seq.output_token_ids, graph=stats, candidate_calls=dispatches,
                        timestamps_ns=stamps),rows

        try:
            a,la=request(0,generated,True,True)
            b,lb=request(1,generated,True,True)
            assert len(la)==len(lb)==generated-1
            assert a["token_ids"] == expected[:generated]
            assert all(torch.isfinite(x).all() and torch.isfinite(y).all() for x,y in zip(la,lb,strict=True))
            first_diff = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"]),1) if x!=y),None)
            matched_logits = zip(la[:first_diff-1],lb[:first_diff-1],strict=True) if first_diff else zip(la,lb,strict=True)
            errors = []
            for x,y in matched_logits:
                delta = x.double() - y.double()
                errors.append(dict(max_abs=float(delta.abs().max()), bitwise_equal=torch.equal(x.view(torch.int16),y.view(torch.int16)),
                                   relative_l2=float(delta.norm()/x.double().norm()),
                                   reference_argmax=int(x.argmax()), candidate_argmax=int(y.argmax())))
            equal = sum(row["bitwise_equal"] for row in errors)
            trials=[]
            result=dict(diagnostic=dict(original=a,candidate=b,logits_bitwise_equal=equal,
                first_differing_token=first_diff, same_context_errors=errors), pairs=trials)
            report["cases"][name]=result
            save(args.output,report)
            del la,lb,matched_logits
            if first_diff is not None or equal != generated-1:
                report["divergence"] = first_diff is not None
                report["logit_mismatch"] = equal != generated-1
                report["complete"] = True
                save(args.output,report)
                print("MLP_SCHEDULE_MODEL_MISMATCH", name, first_diff, equal, flush=True)
                return
            print("MLP_SCHEDULE_MODEL_DIAGNOSTIC_COMPLETE", name, flush=True)
            for index in range(4):
                pair=[]
                for selected in ((0,1) if index%2==0 else (1,0)):
                    row,_=request(selected,NEW_TOKENS)
                    row.update(metrics(row["timestamps_ns"]))
                    pair.append(row)
                paired = sorted(pair,key=lambda item:item["candidate"])
                if trials:
                    assert paired[1]["token_ids"] == trials[0][1]["token_ids"]
                trials.append(paired)
                print(f"PAIR_COMPLETE {name} {index+1}",flush=True)
                save(args.output,report)
            drops=[100*(1-b["tpot_ms"]/a["tpot_ms"]) for a,b in trials]
            result["tpot"]=dict(old=median(a["tpot_ms"] for a,_ in trials),new=median(b["tpot_ms"] for _,b in trials),
                paired_drop_pct=median(drops),drops_pct=drops,wins=sum(v>0 for v in drops))
            save(args.output,report)
        finally:
            for engine in engines:
                engine.model_runner.clear_decode_graph_cache()
    int4_linear.extension = original
    report["complete"]=True
    save(args.output,report)
    print("MLP_SCHEDULE_MODEL_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","probe","extension","output"):
        parser.add_argument("--"+flag, type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
