"""Paired 27B steady Decode with isolated gate/up GEMV layouts and the latest exact stack."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops import int4_linear
from mini_llm.sampling_params import SamplingParams
from raw_decode import metrics, save, NEW_TOKENS
from shared_w4 import load_linears_and_dense
from workload import MODEL_SHA, CONFIG_SHA, sha256, verified_inputs


def main(args):
    path,_ = verified_inputs(args.model,args.prompt_artifact)
    old = json.loads(args.baseline.read_text())
    probe = json.loads(args.probe.read_text())
    assert old["complete"] and probe["complete"] and probe["extension_sha256"] == sha256(args.extension)
    assert old["model_sha256"] == probe["model_sha256"] == MODEL_SHA and old["config_sha256"] == CONFIG_SHA
    spec = spec_from_file_location("int4_gateup_read_probe", args.extension)
    ext = module_from_spec(spec)
    spec.loader.exec_module(ext)
    cfg = Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg,FusedGatherAttention())
    loaded = load_linears_and_dense(model,path,"cuda",expected_linears=496,linear_backend="cuda",
                                   gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True, paired_down=True)
    assert loaded == old["loaded"]
    eligible = {}
    for module in model.modules():
        if isinstance(module,MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
            q,s,m = module.stacked_gate_up
            assert tuple(q.shape) == (34816,2560)
            assert torch.isfinite(s).all() and torch.equal(m.float(),-8*s.float())
            n,kbytes = q.shape
            if args.candidate == "adjacent32":
                tiled = q.reshape(n//2,2,kbytes//2,2)
                packed = tiled.permute(0,2,1,3).contiguous()
                assert torch.equal(tiled,packed.permute(0,2,1,3))
            else:
                tiled = q.reshape(2,n//2,kbytes//2,2)
                packed = tiled.permute(1,2,0,3).contiguous()
                assert torch.equal(tiled,packed.permute(2,0,1,3))
            eligible[q.data_ptr()] = packed.view_as(q)
        if isinstance(module,GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
        if isinstance(module,RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    assert len(eligible)==64
    kernel = {"adjacent32": ext.int4_gemv_adjacent32, "gate_up32": ext.int4_gemv_gate_up32}[args.candidate]
    params = SamplingParams(temperature=0)
    original = int4_linear.extension
    arm = 0
    calls = 0

    def symmetric(q,s,m,x,g):
        nonlocal calls
        if q.data_ptr() in eligible:
            assert g == 128
            calls += 1
            return kernel(eligible[q.data_ptr()],s,m,x,g)
        return original("gemv_group128_vec4_symmetric_rowpair")(q,s,m,x,g)

    def select(kind):
        return symmetric if arm==1 and kind=="gemv_group128_vec4_symmetric_rowpair" else original(kind)

    def capture_rows(runner):
        execute = runner.execute_graph_decode
        rows = []

        def wrap(batch,sampling_params=None):
            logits,tokens = execute(batch,sampling_params)
            rows.append(logits.reshape(-1,cfg.vocab_size)[-1].float().cpu())
            return logits,tokens

        runner.execute_graph_decode = wrap
        return rows,execute

    int4_linear.extension=select
    report=dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,extension_sha256=sha256(args.extension),
                prompts=old["prompts"], loaded=loaded, candidate=args.candidate,
                additional_weight_bytes=sum(t.numel()*t.element_size() for t in eligible.values()), complete=False, cases={})
    seq_id=0
    try:
        for name,ids in old["prompts"].items():
            expected=old["cases"][name]["trials"][0]["token_ids"]
            blocks=ceil((len(ids)+NEW_TOKENS-1)/16)
            engines=[assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
                     for _ in range(2)]
            for engine in engines:
                engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)

            def request(selected,count,diagnostic=False,seed=False):
                nonlocal arm,seq_id,calls
                arm=selected
                calls=0
                engine=engines[arm]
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
                assert seq.output_token_ids == expected[:count]
                stats={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
                assert [stats[k] for k in ("captures","reuses","replays","eager_fallbacks")]==[
                    int(seed),int(not seed),count-1,ceil(len(ids)/128)]
                assert (calls > 0) == (selected==1 and seed)
                assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                            or engine.scheduler.block_manager.used_block_ids)
                assert all(not m.reference_calls for m in model.modules() if isinstance(m,int4_linear.Int4Linear))
                return dict(candidate=bool(arm), token_ids=seq.output_token_ids,graph=stats,
                            timestamps_ns=stamps,candidate_python_calls=calls),rows

            try:
                a,la=request(0,40,True,True)
                b,lb=request(1,40,True,True)
                assert len(la)==len(lb)==39
                assert all(torch.isfinite(x).all() and torch.isfinite(y).all() for x,y in zip(la,lb,strict=True))
                first_diff = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"]),1) if x!=y),None)
                matched_logits = zip(la[:first_diff-1],lb[:first_diff-1],strict=True) if first_diff else zip(la,lb,strict=True)
                errors = [dict(max_abs=(x-y).abs().max().item(), bitwise_equal=torch.equal(x,y)) for x,y in matched_logits]
                equal = sum(row["bitwise_equal"] for row in errors)
                assert equal == 39 and first_diff is None
                trials=[]
                result=dict(diagnostic=dict(original=a,candidate=b,logits_bitwise_equal=equal,
                    first_differing_token=first_diff, same_context_errors=errors), pairs=trials)
                report["cases"][name]=result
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
    finally:
        int4_linear.extension=original
    report["complete"]=True
    save(args.output,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","probe","extension","output"):
        parser.add_argument("--"+flag, type=Path,required=True)
    parser.add_argument("--candidate", choices=("adjacent32","gate_up32"), required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
