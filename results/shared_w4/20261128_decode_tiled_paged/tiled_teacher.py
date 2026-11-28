"""Compare tiled paged and current fused gather at identical Graph Decode contexts."""
import argparse
from math import ceil
import json
from pathlib import Path

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from paged_tiled import TiledPagedAttention
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


class DispatchAttention(FusedGatherAttention):
    def __init__(self):
        super().__init__(compact_kv=True)
        self.candidate = TiledPagedAttention()
        self.split = False

    def _decode_attention(self, *args):
        method = self.candidate._decode_attention if self.split else super()._decode_attention
        return method(*args)


def collect(model, config, attention, name, prompt, teacher, *, split, blocks):
    attention.split = split
    engine = assemble_hybrid_engine(model, config, block_size=16, num_blocks=blocks,
                                    max_num_batched_tokens=128)
    runner = engine.model_runner
    runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, reuse=False)
    seq = Sequence(0, name, prompt.copy(), max_new_tokens=len(teacher))
    engine.add_request(seq)
    sampling = SamplingParams(temperature=0)
    rows = []
    natural_ids = []
    execute = runner.execute_graph_decode
    wait = runner.wait_graph_token_readback

    def execute_recorded(batch, params):
        # The sequence already contains the teacher ID handed back last step.
        pos = len(seq.output_token_ids)
        assert 0 < pos < len(teacher) and batch.input_token_id == teacher[pos-1]
        session = runner._graph_sessions.get(batch.seq_id)
        if session is not None:
            session.invalidate_feedback()
        logits, generated = execute(batch, params)
        rows.append(logits.float().cpu().flatten())
        return logits, generated

    def wait_for_teacher():
        ids = wait()
        assert len(ids) == 1
        natural_ids.extend(ids)
        return [teacher[len(seq.output_token_ids)]]

    runner.execute_graph_decode = execute_recorded
    runner.wait_graph_token_readback = wait_for_teacher
    try:
        while not seq.is_finished:
            engine.step(sampling)
        assert seq.output_token_ids == teacher and len(rows) == len(teacher)-1
        stats = runner.decode_graph_stats.copy()
        assert (stats["captures"], stats["replays"], stats["eager_fallbacks"]) == (
            1, len(teacher)-1, ceil(len(prompt)/128))
        assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                    or engine.scheduler.block_manager.used_block_ids)
        return rows, natural_ids, stats
    finally:
        runner.clear_decode_graph_cache()


def compare(a, b, a_id, b_id, target):
    assert a.shape == b.shape == (248320,)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    error = (a-b).abs()
    top = a.topk(2).values
    assert int(a.argmax()) == a_id and int(b.argmax()) == b_id
    return dict(finite=True, bitwise_equal=torch.equal(a,b),
                max_abs=float(error.max()), mean_abs=float(error.mean()),
                relative_l2=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(a)),
                reference_token=a_id, tiled_token=b_id, teacher_token=target,
                reference_top1_margin=float(top[0]-top[1]),
                reference_logit_at_tiled_id=float(a[b_id]), tiled_logit_at_reference_id=float(b[a_id]),
                tiled_top1_margin=float(b.topk(2).values.diff().abs()[0]))


def main(args):
    torch.set_num_threads(4)
    file, short = verified_inputs(args.model,args.prompt_artifact)
    baseline = json.loads(args.baseline.read_text())
    assert baseline["model_sha256"] == MODEL_SHA and baseline["config_sha256"] == CONFIG_SHA
    assert baseline["complete"] and baseline["prompts"]["repeat128"] == short
    config = Qwen35Config.from_path(args.model)
    attention = DispatchAttention()
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config,attention)
    loaded = load_linears_and_dense(model,file,"cuda",expected_linears=496,linear_backend="cuda",
                                   gemm_backend="ordered_prefill_gdn_ab",symmetric_vec4=True,paired_down=True,paired_gate_up=True)
    assert loaded == baseline["loaded"]
    linears = []
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
        if isinstance(module, Int4Linear):
            linears.append(module)
    report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, complete=False, cases={})
    for name,prompt in baseline["prompts"].items():
        teacher = baseline["cases"][name]["trials"][0]["token_ids"][:args.tokens]
        blocks = ceil((len(prompt)+255)/16)
        assert blocks in (24,144)
        a, a_ids, a_stats = collect(model,config,attention,name,prompt,teacher,split=False,blocks=blocks)
        b, b_ids, b_stats = collect(model,config,attention,name,prompt,teacher,split=True,blocks=blocks)
        assert not any(m.reference_calls for m in linears)
        assert a_ids == teacher[1:]
        steps = [dict(output_index=i, **compare(x,y,r,s,t)) for i,(x,y,r,s,t) in
                 enumerate(zip(a,b,a_ids,b_ids,teacher[1:],strict=True), start=2)]
        report["cases"][name] = dict(blocks=blocks,prompt_ids=prompt,teacher_ids=teacher,
             reference_graph=a_stats,tiled_graph=b_stats,steps=steps,
             first_argmax_difference=next((s["output_index"] for s in steps
                                           if s["reference_token"]!=s["tiled_token"]),None))
        print("DIAGNOSTIC_COMPLETE",name,flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for arg in ("model","prompt-artifact","baseline","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--tokens",type=int,default=40)
    args=parser.parse_args()
    assert 2 <= args.tokens <= 256 and not args.output.exists()
    with torch.inference_mode():
        main(args)
