"""Same-weight 27B AB/BA of packed LM Head on the Decode Graph path only."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from probe import (FusedGatherAttention, GatedDeltaNet, MLP, Qwen35Config,
                   Qwen35ForCausalLM, RMSNorm, SamplingParams, Sequence,
                   assemble_hybrid_engine, compare, load_linears_and_dense, pack)
from raw_decode import NEW_TOKENS, metrics, save
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs
from mini_llm.ops.int4_linear import Int4Linear


def main(args):
    torch.set_num_threads(4)
    assert torch.cuda.get_device_capability()==(12,0)
    probe=json.loads(args.probe.read_text())
    assert probe["complete"] and probe["model_sha256"]==MODEL_SHA
    assert sha256(args.extension)==probe["extension_sha256"]
    arm_key="packed4"
    assert all(row[arm_key]<row["torch"] for row in probe["rounds"])
    assert all(rows[arm_key]["bitwise_equal_to_matching_raw"]
               and rows[arm_key]["reference_argmax"]==rows[arm_key]["actual_argmax"]
               for rows in probe["correctness"].values())
    spec=spec_from_file_location("shared_lmhead12",args.extension)
    ext=module_from_spec(spec)
    spec.loader.exec_module(ext)
    weights,short=verified_inputs(args.model,args.prompt_artifact)
    history=json.loads(args.history.read_text())
    prompts=history["prompts"]
    assert prompts["repeat128"]==short and history["model_sha256"]==MODEL_SHA
    cfg=Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model=Qwen35ForCausalLM(cfg,FusedGatherAttention(compact_kv=True,varlen_kv=True))
    loaded=load_linears_and_dense(model,weights,"cuda",expected_linears=496,linear_backend="cuda",
        gemm_backend="ordered_prefill_gdn_ab",symmetric_vec4=True,paired_down=True,paired_gate_up=True,
        gdn_lane_pack=True)
    assert loaded["packed_linears"]==496
    for module in model.modules():
        if isinstance(module,MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up=True
        elif isinstance(module,GatedDeltaNet):
            module.prepare_stacked_ab()
            module.fuse_decode_conv=True
        elif isinstance(module,RMSNorm):
            module.fuse_decode_norm=module.fuse_gdn_norm=True
    head=model.lm_head
    packed,tiles=pack(weights,head.weight.device)
    packed_bytes=sum(t.nbytes for t in packed)
    assert packed_bytes==probe["packed_bytes"] and tiles==probe["escape_tiles"]
    head_original=head.forward
    forward_decode=model.forward_decode_token
    arm=False
    in_decode=False
    packed_calls=0

    def candidate_head(x):
        nonlocal packed_calls
        if not (arm and in_decode):
            return head_original(x)
        assert x.shape==(1,head.in_features)
        packed_calls+=1
        return ext.packed4(x.contiguous(),head.out_features,*packed).reshape(1,-1)

    def decode(*a,**kw):
        nonlocal in_decode
        assert not in_decode
        in_decode=True
        try:
            return forward_decode(*a,**kw)
        finally:
            in_decode=False

    head.forward=candidate_head
    model.forward_decode_token=decode
    report=dict(complete=False,model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompts=prompts,
                raw_head_bytes=probe["raw_bytes"],additional_head_bytes=packed_bytes,loaded=loaded,
                extension_sha256=probe["extension_sha256"],cases={})
    params=SamplingParams(temperature=0)
    seq_id=0
    try:
        for name,ids in prompts.items():
            expected=history["cases"][name]["trials"][0]["token_ids"]
            engines=[assemble_hybrid_engine(model,cfg,num_blocks=ceil((len(ids)+NEW_TOKENS-1)/16),
                                            max_num_batched_tokens=128) for _ in range(2)]
            for engine in engines:
                engine.model_runner.enable_decode_graph(max_blocks=engine.scheduler.block_manager.num_blocks,
                                                        warmup_steps=2,reuse=True)

            def request(selected,diagnostic=False):
                nonlocal arm,seq_id,packed_calls
                arm=bool(selected)
                packed_calls=0
                engine=engines[selected]
                runner=engine.model_runner
                rows=[]
                execute=runner.execute_graph_decode

                def execute_record(batch,sampling_params=None):
                    logits,tokens=execute(batch,sampling_params)
                    rows.append(logits.reshape(-1,cfg.vocab_size)[-1].cpu())
                    return logits,tokens

                if diagnostic:
                    runner.execute_graph_decode=execute_record
                seq=Sequence(seq_id,name,ids.copy(),max_new_tokens=NEW_TOKENS)
                seq_id+=1
                before=runner.decode_graph_stats.copy()
                torch.cuda.synchronize()
                start=perf_counter_ns()
                stamps=[]
                try:
                    engine.add_request(seq)
                    while not seq.is_finished:
                        outputs=engine.step(params)["sampled_tokens"]
                        stamps.extend([perf_counter_ns()-start]*len(outputs))
                finally:
                    runner.execute_graph_decode=execute
                torch.cuda.synchronize()
                assert len(stamps)==NEW_TOKENS
                graph={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
                assert tuple(graph[k] for k in ("captures","reuses","replays","eager_fallbacks"))==(
                    int(diagnostic),int(not diagnostic),NEW_TOKENS-1,ceil(len(ids)/128))
                assert (packed_calls>0)==(arm and diagnostic)
                assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                            or engine.scheduler.block_manager.used_block_ids)
                assert all(not m.reference_calls for m in model.modules() if isinstance(m,Int4Linear))
                row=dict(candidate=arm,token_ids=seq.output_token_ids,timestamps_ns=stamps, graph=graph,
                         packed_python_calls=packed_calls)
                if not diagnostic:
                    row.update(metrics(stamps))
                return row,rows

            try:
                a,la=request(0,True)
                b,lb=request(1,True)
                assert a["token_ids"]==expected and len(la)==len(lb)==255
                first_diff=next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"],strict=True),1)
                                 if x!=y),None)
                count=first_diff-1 if first_diff else 255
                same_context=[compare(x,y) for x,y in zip(la[:count],lb[:count],strict=True)]
                del la,lb
                result=dict(diagnostic=dict(original=a,candidate=b,first_differing_token=first_diff,
                                            same_context=same_context),pairs=[])
                report["cases"][name]=result
                save(args.output,report)
                if first_diff is not None:
                    print(f"TOKEN_DIVERGENCE {name} {first_diff}",flush=True)
                    raise RuntimeError("Candidate changed the greedy continuation")
                print(f"FULL_DIAGNOSTIC_COMPLETE {name}",flush=True)
                for index in range(4):
                    pair=[]
                    for selected in ((0,1) if index%2==0 else (1,0)):
                        item,_=request(selected)
                        assert item["token_ids"]==expected
                        pair.append(item)
                    result["pairs"].append(sorted(pair,key=lambda item:item["candidate"]))
                    print(f"PAIR_COMPLETE {name} {index+1}",flush=True)
                    save(args.output,report)
                drops=[100*(1-b["tpot_ms"]/a["tpot_ms"]) for a,b in result["pairs"]]
                result["tpot"]=dict(
                    baseline_ms=median(a["tpot_ms"] for a,_ in result["pairs"]),
                    candidate_ms=median(b["tpot_ms"] for _,b in result["pairs"]),
                    paired_drop_pct=median(drops),drops_pct=drops,wins=sum(d>0 for d in drops))
                save(args.output,report)
            finally:
                for engine in engines:
                    engine.model_runner.clear_decode_graph_cache()
    finally:
        head.forward=head_original
        model.forward_decode_token=forward_decode
    report["complete"]=True
    save(args.output,report)
    print("LM_HEAD_PACK12_MODEL_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("model","prompt-artifact","history","probe","extension","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        main(args)
