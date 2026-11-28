"""Paired 27B steady Decode with GPU valid-length native SDPA and the latest exact stack."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from flash_backend import flash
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


class DispatchAttention(FusedGatherAttention):
    def __init__(self, splits):
        super().__init__(compact_kv=True, varlen_kv=True)
        self.use_flash = False
        self.splits = splits

    def _decode_attention(self, *args):
        if self.use_flash:
            return flash(*args, splits=self.splits)
        return super()._decode_attention(*args)


def main(args):
    path,_ = verified_inputs(args.model,args.prompt_artifact)
    old = json.loads(args.baseline.read_text())
    probe = json.loads(args.probe.read_text())
    assert old["complete"] and probe["complete"]
    assert old["model_sha256"] == probe["model_sha256"] == MODEL_SHA and old["config_sha256"] == CONFIG_SHA
    case = probe["cases"]["wiki2048"]
    choices = {
        name: min(times[name]["paired_drop_pct"] for times in case["timings"].values())
        for name in case["timings"]["175"] if name.startswith("flash_split")
    }
    assert choices and max(choices.values()) > 15, choices
    selected_backend = max(choices, key=choices.__getitem__)
    splits = int(selected_backend.removeprefix("flash_split"))
    cfg = Qwen35Config.from_path(args.model)
    attention = DispatchAttention(splits)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, attention)
    loaded = load_linears_and_dense(model, path, "cuda", expected_linears=496, linear_backend="cuda",
                                    gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True,
                                    paired_down=True, paired_gate_up=True, gdn_lane_pack=True)
    assert loaded == old["loaded"]
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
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

    assert sha256(args.corpus) == old["corpus_sha256"]
    with np.load(args.corpus, allow_pickle=False) as corpus:
        wiki=corpus["wikitext2"]
        assert wiki.ndim==2 and wiki.shape[0]>=3 and wiki.shape[1]>=3072
        assert np.issubdtype(wiki.dtype,np.integer)
        assert wiki[1,1024:3072].tolist()==old["prompts"]["wiki2048"]
        prompts={f"wiki_row{row}_{start}":wiki[row,start:start+2048].tolist()
                 for row,start in ((0,0),(2,1024))}
    assert all(len(set(ids))>100 and ids!=old["prompts"]["wiki2048"] for ids in prompts.values())
    report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, corpus_sha256=old["corpus_sha256"],
                  prompts=prompts, loaded=loaded, candidate=selected_backend, complete=False, cases={})
    seq_id = 0
    for name,ids in prompts.items():
        blocks=ceil((len(ids)+NEW_TOKENS-1)/16)
        engines=[assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
                 for _ in range(2)]
        for engine in engines:
            engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)

        def request(selected,count,diagnostic=False,seed=False):
            nonlocal seq_id
            attention.use_flash = bool(selected)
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
            stats={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert [stats[k] for k in ("captures","reuses","replays","eager_fallbacks")]==[
                int(seed),int(not seed),count-1,ceil(len(ids)/128)]
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m,int4_linear.Int4Linear))
            return dict(candidate=bool(selected), token_ids=seq.output_token_ids, graph=stats,
                        timestamps_ns=stamps),rows

        try:
            count = 128
            a,la=request(0,count,True,True)
            b,lb=request(1,count,True,True)
            assert len(la)==len(lb)==count-1
            assert all(torch.isfinite(x).all() and torch.isfinite(y).all() for x,y in zip(la,lb,strict=True))
            first_diff = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"]),1) if x!=y),None)
            matched_logits = zip(la[:first_diff-1],lb[:first_diff-1],strict=True) if first_diff else zip(la,lb,strict=True)
            errors = []
            for x,y in matched_logits:
                delta = (x-y).double()
                errors.append(dict(max_abs=float(delta.abs().max()), bitwise_equal=torch.equal(x,y),
                                   relative_l2=float(delta.norm()/x.double().norm()),
                                   reference_argmax=int(x.argmax()), candidate_argmax=int(y.argmax()),
                                   reference_top2_values=x.topk(2).values.tolist(),
                                   candidate_top2_values=y.topk(2).values.tolist()))
            equal = sum(row["bitwise_equal"] for row in errors)
            result=dict(diagnostic=dict(original=a,candidate=b,logits_bitwise_equal=equal,
                first_differing_token=first_diff, same_context_errors=errors))
            report["cases"][name]=result
            save(args.output,report)
            del la,lb,matched_logits
            print("FLASH_CORPUS_CASE_COMPLETE",name,first_diff,flush=True)
        finally:
            for engine in engines:
                engine.model_runner.clear_decode_graph_cache()
    report["complete"]=True
    save(args.output,report)
    print("FLASH_CORPUS_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","probe","corpus","output"):
        parser.add_argument("--"+flag, type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
