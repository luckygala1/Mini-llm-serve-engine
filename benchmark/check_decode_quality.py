"""Teacher-forced single-row decode across archived tokenized text, code and math."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_llm.engine.hybrid_factory import build_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams


def run(engine, seq_id, tokens, gemv, fused, gated=False, epilogue=False, conv=False):
    for m in engine.model_runner.model.modules():
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = conv
        if isinstance(m, MLP):
            m.fuse_gate_up = epilogue
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = fused
            m.fuse_gdn_norm = gated
        if isinstance(m, Int4Linear):
            m.gemv_backend = gemv
    prefix, targets = tokens[:64], tokens[64:]
    seq = Sequence(seq_id, "teacher forcing", prefix, max_new_tokens=len(targets))
    logits = []
    def teacher(scores, params):
        logits.append(scores[0].detach().float().cpu())
        return scores.new_tensor([targets[len(logits)-1]], dtype=torch.long)
    engine.add_request(seq)
    with patch.object(engine.sampler, "sample", teacher):
        for _ in targets:
            engine.step(SamplingParams(temperature=0))
    assert seq.output_token_ids == targets and not seq.block_table
    assert not engine.scheduler.block_manager.used_block_ids and not engine.model_runner.gdn_states.seq_to_slot
    values = torch.stack(logits)
    assert torch.isfinite(values).all()
    return values


def compare(x, y, targets):
    logp, logq = x.double().log_softmax(-1), y.double().log_softmax(-1)
    rows = torch.arange(len(targets))
    return dict(top1_agree=(x.argmax(-1)==y.argmax(-1)).tolist(),
                reference_nll=(-logp[rows,targets]).tolist(), candidate_nll=(-logq[rows,targets]).tolist(),
                kl=(logp.exp()*(logp-logq)).sum(-1).tolist(),
                max_abs=(x-y).abs().amax(-1).tolist())


def main():
    p = argparse.ArgumentParser()
    for name in ("model","checkpoint","chunks","output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--gdn-only", action="store_true", help="Compare decoder norm alone with decoder + gated GDN norm")
    p.add_argument("--lm-head-only", action="store_true")
    p.add_argument("--gdn-inputs-only", action="store_true")
    p.add_argument("--cumulative-vec4", action="store_true", help="Compare original INT4 with the full MLP vector-read stack")
    p.add_argument("--cumulative", action="store_true")
    p.add_argument("--outputs-only", action="store_true")
    p.add_argument("--query-only", action="store_true")
    p.add_argument("--kv-only", action="store_true")
    p.add_argument("--conv-only", action="store_true")
    p.add_argument("--head-vec4-only", action="store_true")
    p.add_argument("--mlp-vec4-only", action="store_true")
    p.add_argument("--down-vec4-only", action="store_true")
    p.add_argument("--epilogue-only", action="store_true")
    a=p.parse_args()
    with a.output.open("x") as out:
        report=dict(passed=False, cases=[])
        try:
            assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip()
            assert torch.cuda.mem_get_info()[0] >= 24*1024**3
            report.update(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
                          dataset_sha256=hashlib.sha256(a.chunks.read_bytes()).hexdigest(),
                          checkpoint_index_sha256=hashlib.sha256((a.checkpoint/"quantized_index.json").read_bytes()).hexdigest(),
                          torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
            engine,_=build_hybrid_engine(a.model,a.checkpoint,gemv_backend="mlp_w4",attention_backend="graph_paged",
                                         decode_graph=False,max_num_batched_tokens=64)
            with np.load(a.chunks,allow_pickle=False) as chunks:
                for domain in ("wikitext2","code","math"):
                    for index in range(len(chunks[domain]) if a.cumulative_vec4 or a.cumulative or a.outputs_only or a.query_only or a.kv_only or a.epilogue_only or a.down_vec4_only or a.mlp_vec4_only or a.head_vec4_only or a.conv_only else 2):
                        ids=chunks[domain][index,:97 if a.cumulative_vec4 or a.cumulative or a.outputs_only or a.query_only or a.kv_only or a.epilogue_only or a.down_vec4_only or a.mlp_vec4_only or a.head_vec4_only or a.conv_only else 81].astype(int).tolist()
                        seq=3*len(report["cases"])
                        if a.conv_only:
                            ref = run(engine,seq,ids,"decoder_mlp_head_vec4",True,True)
                            cand = run(engine,seq+1,ids,"decoder_mlp_head_vec4",True,True,conv=True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, conv=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.head_vec4_only:
                            ref = run(engine,seq,ids,"decoder_mlp_vec4",True,True)
                            cand = run(engine,seq+1,ids,"decoder_mlp_head_vec4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, head_vec4=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.mlp_vec4_only:
                            ref = run(engine,seq,ids,"decoder_down_vec4",True,True)
                            cand = run(engine,seq+1,ids,"decoder_mlp_vec4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, mlp_vec4=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.epilogue_only or a.down_vec4_only:
                            ref = run(engine,seq,ids,"decoder_w4",True,True)
                            cand = run(engine,seq+1,ids,"decoder_down_vec4" if a.down_vec4_only else "decoder_w4",
                                       True,True,epilogue=a.epilogue_only)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, **{("down_vec4" if a.down_vec4_only else "epilogue"):
                                    compare(ref[1:],cand[1:],targets)}))
                            continue
                        if a.kv_only:
                            ref = run(engine,seq,ids,"mlp_gdn_out_q_w4",True,True)
                            cand = run(engine,seq+1,ids,"decoder_w4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, kv=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.query_only:
                            ref = run(engine,seq,ids,"mlp_gdn_out_w4",True,True)
                            cand = run(engine,seq+1,ids,"mlp_gdn_out_q_w4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, query=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.outputs_only:
                            ref = run(engine,seq,ids,"mlp_gdn_w4",True,True)
                            cand = run(engine,seq+1,ids,"mlp_gdn_out_w4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, outputs=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.cumulative or a.cumulative_vec4:
                            ref = run(engine,seq,ids,"baseline",False,False)
                            cand = run(engine,seq+1,ids,"decoder_mlp_vec4" if a.cumulative_vec4 else "mlp_gdn_w4",True,True)
                            targets = ids[65:]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, cumulative=compare(ref[1:],cand[1:],targets)))
                            continue
                        if a.lm_head_only or a.gdn_inputs_only:
                            ref = run(engine,seq,ids,"mlp_w4",True,True)
                            route = "mlp_gdn_w4" if a.gdn_inputs_only else "mlp_lm_w4"
                            cand = run(engine,seq+1,ids,route,True,True)
                            targets = ids[65:81]
                            report["cases"].append(dict(domain=domain,row=index,prompt_length=64,
                                decode_targets=targets, **{("gdn_inputs_vs_base" if a.gdn_inputs_only else "lm_vs_base"):
                                    compare(ref[1:],cand[1:],targets)}))
                            continue
                        if a.gdn_only:
                            norm = run(engine,seq,ids,"mlp_w4",True)
                            gated = run(engine,seq+1,ids,"mlp_w4",True,True)
                            targets = ids[65:81]
                            report["cases"].append(dict(domain=domain, row=index, prompt_length=64,
                                decode_targets=targets, gated_vs_norm=compare(norm[1:], gated[1:], targets)))
                            continue
                        base=run(engine,seq,ids,"warp_reduce",False)
                        mlp=run(engine,seq+1,ids,"mlp_w4",False)
                        norm=run(engine,seq+2,ids,"mlp_w4",True)
                        # Ignore the first prediction, which is produced by prefill.
                        targets=ids[65:81]
                        report["cases"].append(dict(domain=domain,row=index,prompt_length=64,decode_targets=targets,
                            mlp_vs_base=compare(base[1:],mlp[1:],targets),
                            norm_vs_mlp=compare(mlp[1:],norm[1:],targets),
                            combined_vs_base=compare(base[1:],norm[1:],targets)))
            report["passed"]=True
        finally:
            json.dump(report,out,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
