"""Compare fused GDN gates with CUDA ATen and run matched steady Decode."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.ops.int4_linear import extension
from mini_llm.ops.gdn_ab_gates import fused_gdn_ab_gates
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops import int4_linear
from mini_llm.sampling_params import SamplingParams
from raw_decode import metrics, save, NEW_TOKENS
from shared_w4 import load_linears_and_dense
from workload import MODEL_SHA, CONFIG_SHA, verified_inputs


def micro(modules):
    fn = extension("gemv_warp_reduce")
    picks = [modules[i] for i in (0,5,11,17,23,29,35,41,47)]
    rng = torch.Generator(device="cuda").manual_seed(20261128)
    x = torch.randn(5120,dtype=torch.bfloat16,device="cuda",generator=rng)
    ab = [fn(*m.stacked_ab,x,128) for m in picks]
    def separate(m, y):
        b,a = y.bfloat16().reshape(1,-1).chunk(2,dim=-1)
        decay = (-m.A_log.float().exp()*torch.nn.functional.softplus(a.float()+m.dt_bias)).unsqueeze(0)
        return decay,b.sigmoid().unsqueeze(0)
    def stacked(m, y):
        return fused_gdn_ab_gates(y,m.negative_exp_a,m.dt_bias)
    bodies={"separate":separate,"stacked":stacked}
    graphs,settings={},{}
    for name,body in bodies.items():
        for m,y in zip(picks,ab,strict=True):
            body(m,y)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs=[body(m,y) for m,y in zip(picks,ab,strict=True)]
        graphs[name],settings[name]=graph,outputs

    checks=[]
    for run in range(3):
        if run<2:
            x.copy_(-x.roll(113))
            for m,o in zip(picks,ab,strict=True):
                o.copy_(fn(*m.stacked_ab,x,128))
        else:
            for o in ab:
                o.copy_(torch.linspace(-120, 120,96,device="cuda"))
        for g in graphs.values():
            g.replay()
        for a,b in zip(settings["separate"],settings["stacked"],strict=True):
            row=[]
            for expected,actual in zip(a,b,strict=True):
                assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
                dtype=torch.int32 if actual.dtype==torch.float32 else torch.int16
                mask=expected.view(dtype)!=actual.view(dtype)
                row.append(dict(changed=int(mask.sum()),max_abs=float((actual.float()-expected.float()).abs().max())))
            checks.append(row)
    print("GATE_CONTRACT", checks,flush=True)
    times={k:[] for k in bodies}
    for i in range(12):
        for name in (list(bodies) if i%2==0 else list(reversed(bodies))):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            g=graphs[name]
            for _ in range(3):
                g.replay()
            a.record()
            for _ in range(12):
                g.replay()
            b.record()
            b.synchronize()
            times[name].append(a.elapsed_time(b)*1000/(12*len(picks)))
    paired=[100*(1-b/a) for a,b in zip(times["separate"],times["stacked"],strict=True)]
    return dict(verified_pairs=len(checks), gate_errors=checks, samples_us=times, median_us={k:median(v) for k,v in times.items()},
                drops_pct=paired, paired_drop_pct=median(paired),wins=sum(x>0 for x in paired))


def main(args):
    path,_ = verified_inputs(args.model,args.prompt_artifact)
    old = json.loads(args.baseline.read_text())
    assert old["complete"] and old["model_sha256"]==MODEL_SHA and old["config_sha256"]==CONFIG_SHA
    cfg = Qwen35Config.from_path(args.model)
    attention = FusedGatherAttention(compact_kv=True,varlen_kv=True)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, attention)
    loaded = load_linears_and_dense(model, path, "cuda", expected_linears=496, linear_backend="cuda",
                                    gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True,
                                    paired_down=True, paired_gate_up=True, gdn_lane_pack=True)
    assert loaded == old["loaded"]
    modules=[]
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
            modules.append(module)
        if isinstance(module, PagedAttention):
            before = [getattr(proj,k) for proj in (module.q_proj,module.k_proj,module.v_proj)
                      for k in ("qweight","scale","minimum")]
            module.prepare_stacked_qkv()
            after = [getattr(proj,k) for proj in (module.q_proj,module.k_proj,module.v_proj)
                     for k in ("qweight","scale","minimum")]
            assert all(torch.equal(a,b) for a,b in zip(before,after,strict=True))
            assert all(u.is_contiguous() and u.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
                       for u,v in zip(after,module.stacked_qkv*3,strict=True))
            module.fuse_qkv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    assert len(modules)==48
    del before,after
    params = SamplingParams(temperature=0)

    def capture_rows(runner):
        execute = runner.execute_graph_decode
        rows = []

        def wrap(batch,sampling_params=None):
            logits,tokens = execute(batch,sampling_params)
            rows.append(logits.reshape(-1,cfg.vocab_size)[-1].float().cpu())
            return logits,tokens

        runner.execute_graph_decode = wrap
        return rows,execute

    report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, prompts=old["prompts"], loaded=loaded,
                  candidate="fused_gdn_ab_gates", complete=False, cases={}, modules=len(modules))
    report["micro"] = micro(modules)
    save(args.output,report)
    if any(pair[1]["changed"] for pair in report["micro"]["gate_errors"]):
        raise RuntimeError("Fused BF16 beta differs from CUDA ATen")
    print("GDN_AB_GATES_MICRO_COMPLETE",report["micro"],flush=True)
    seq_id = 0
    for name,ids in old["prompts"].items():
        expected=old["cases"][name]["trials"][0]["token_ids"]
        blocks=ceil((len(ids)+NEW_TOKENS-1)/16)
        engines=[assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
                 for _ in range(2)]
        for engine in engines:
            engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)

        def request(selected,count,diagnostic=False,seed=False):
            nonlocal seq_id
            for module in modules:
                module.fuse_ab_gates = bool(selected)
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
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m,int4_linear.Int4Linear))
            return dict(candidate=bool(selected), token_ids=seq.output_token_ids, graph=stats,
                        timestamps_ns=stamps),rows

        try:
            a,la=request(0,40,True,True)
            b,lb=request(1,40,True,True)
            assert a["token_ids"] == expected[:40] and len(la)==len(lb)==39
            assert all(torch.isfinite(x).all() and torch.isfinite(y).all() for x,y in zip(la,lb,strict=True))
            first_diff = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"]),1) if x!=y),None)
            matched_logits = zip(la[:first_diff-1],lb[:first_diff-1],strict=True) if first_diff else zip(la,lb,strict=True)
            errors = []
            for x,y in matched_logits:
                delta = (x-y).double()
                errors.append(dict(max_abs=float(delta.abs().max()), bitwise_equal=torch.equal(x,y),
                                   relative_l2=float(delta.norm()/x.double().norm()),
                                   reference_argmax=int(x.argmax()), candidate_argmax=int(y.argmax())))
            equal = sum(row["bitwise_equal"] for row in errors)
            trials=[]
            result=dict(diagnostic=dict(original=a,candidate=b,logits_bitwise_equal=equal,
                first_differing_token=first_diff, same_context_errors=errors), pairs=trials)
            report["cases"][name]=result
            save(args.output,report)
            del la,lb,matched_logits
            if first_diff is not None or equal != 39:
                report["divergence"] = True
                report["complete"] = True
                save(args.output,report)
                print("GDN_AB_GATES_MODEL_NUMERICAL_DIFFERENCE", first_diff, flush=True)
                return
            print("GDN_AB_GATES_MODEL_DIAGNOSTIC_COMPLETE",flush=True)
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
    report["complete"]=True
    save(args.output,report)
    print("GDN_AB_GATES_MODEL_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","output"):
        parser.add_argument("--"+flag, type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
