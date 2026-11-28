"""Paired 27B steady Decode isolating fused gather before the same SDPA."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops import int4_linear
from mini_llm.sampling_params import SamplingParams
from raw_decode import metrics, save, NEW_TOKENS
from shared_w4 import load_linears_and_dense
from paged_gather import FusedGatherAttention
from workload import MODEL_SHA, CONFIG_SHA, verified_inputs


def main(args):
    path,_ = verified_inputs(args.model,args.prompt_artifact)
    old = json.loads(args.baseline.read_text())
    assert old["complete"] and old["model_sha256"] == MODEL_SHA and old["config_sha256"] == CONFIG_SHA
    cfg = Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg,GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(model,path,"cuda",expected_linears=496,linear_backend="cuda",
                                   gemm_backend="ordered_prefill_gdn_ab",symmetric_vec4=True)
    assert loaded == old["loaded"]
    gdn_layers = 0
    for module in model.modules():
        if isinstance(module,MLP):
            module.prepare_stacked_gate_up()
            module.fuse_gate_up = True
        if isinstance(module,GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
            gdn_layers += 1
        if isinstance(module,RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    assert gdn_layers == 48
    attention_layers = [layer.self_attn for layer in model.layers if layer.kind == "full_attention"]
    assert len(attention_layers) == 16
    backends = GraphPagedAttentionBackend(), FusedGatherAttention()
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

    report=dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,
                prompts=old["prompts"], loaded=loaded, complete=False, cases={})
    seq_id=0
    for name,ids in old["prompts"].items():
        expected=old["cases"][name]["trials"][0]["token_ids"]
        blocks=ceil((len(ids)+NEW_TOKENS-1)/16)
        engines=[assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
                 for _ in range(2)]
        for engine in engines:
            engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)

        def request(selected,count,diagnostic=False,seed=False):
            nonlocal seq_id
            for layer in attention_layers:
                layer.backend = backends[selected]
            engine=engines[selected]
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
            assert len(stamps)==count and seq.output_token_ids==expected[:count]
            stats={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert [stats[k] for k in ("captures","reuses","replays","eager_fallbacks")]==[
                int(seed),int(not seed),count-1,ceil(len(ids)/128)]
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m,int4_linear.Int4Linear))
            return dict(candidate=bool(selected), token_ids=seq.output_token_ids,graph=stats,
                        timestamps_ns=stamps),rows

        try:
            a,la=request(0,40,True,True)
            b,lb=request(1,40,True,True)
            assert len(la)==len(lb)==39
            assert all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(la,lb,strict=True))
            trials=[]
            result=dict(diagnostic=dict(original=a,candidate=b,logits_bitwise_equal=39), pairs=trials)
            report["cases"][name]=result
            for index in range(4):
                pair=[]
                for selected in ((0,1) if index%2==0 else (1,0)):
                    row,_=request(selected,NEW_TOKENS)
                    row.update(metrics(row["timestamps_ns"]))
                    pair.append(row)
                trials.append(sorted(pair,key=lambda item:item["candidate"]))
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


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","output"):
        parser.add_argument("--"+flag, type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
