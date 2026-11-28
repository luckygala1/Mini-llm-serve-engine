"""Isolate a current-step Attention change from preceding KV and recurrent-state drift."""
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
from flash_backend import flash
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


class DispatchAttention(FusedGatherAttention):
    def __init__(self):
        super().__init__(compact_kv=True, varlen_kv=True)
        self.mode = "reference"
        self.target_position = 0
        self.recording = False
        self.trace = {}

    def record(self, name, tensor):
        if self.recording:
            self.trace[name] = tensor.detach().clone()

    def trace_module(self, name, module):
        def collect(_, inputs, output):
            self.record(name + ".input", inputs[0])
            self.record(name + ".output", output)
        return module.register_forward_hook(collect)

    def _decode_attention(self, q, k, v, layer, metadata, cache):
        args = (q, k, v, layer, metadata, cache)
        reference = super()._decode_attention(*args)
        if self.mode == "reference":
            output = reference
        else:
            trial = flash(*args, splits=8)
            select = metadata.positions == self.target_position
            output = torch.where(select.view(1, 1, 1), trial, reference)
        self.record(f"attention.{layer}.query", q)
        self.record(f"attention.{layer}.key", k)
        self.record(f"attention.{layer}.value", v)
        self.record(f"attention.{layer}.at_same_input_compact", reference)
        self.record(f"attention.{layer}.selected", output)
        return output


def collect(model, config, attention, name, prompt, teacher, *, mode, blocks):
    attention.mode = mode
    attention.trace.clear()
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
        named_tensors = {name: tensor.float().cpu() for name, tensor in attention.trace.items()}
        attention.trace.clear()
        return rows, natural_ids, stats, named_tensors
    finally:
        runner.clear_decode_graph_cache()


def compare(a, b, a_id, b_id, target):
    assert a.shape == b.shape == (248320,)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    error = (a-b).abs()
    top_a, top_b = a.topk(4), b.topk(4)
    assert int(a.argmax()) == a_id and int(b.argmax()) == b_id
    return dict(finite=True, bitwise_equal=torch.equal(a,b),
                max_abs=float(error.max()), mean_abs=float(error.mean()),
                relative_l2=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(a)),
                reference_token=a_id, flash_token=b_id, teacher_token=target,
                reference_top_ids=top_a.indices.tolist(), reference_top_values=top_a.values.tolist(),
                flash_top_ids=top_b.indices.tolist(), flash_top_values=top_b.values.tolist(),
                reference_logit_at_flash_id=float(a[b_id]), flash_logit_at_reference_id=float(b[a_id]))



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
                                   gemm_backend="ordered_prefill_gdn_ab",symmetric_vec4=True,paired_down=True,paired_gate_up=True,gdn_lane_pack=True)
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
    report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, complete=False, candidate="flash_split8")
    name = "wiki2048"
    prompt = baseline["prompts"][name]
    teacher = baseline["cases"][name]["trials"][0]["token_ids"][:25]
    assert len(prompt) == 2048 and len(teacher) == 25
    attention.target_position = len(prompt) + len(teacher) - 2
    forward_decode = model.forward_decode_token
    def recorded_decode(*a, **kw):
        attention.recording = True
        try:
            return forward_decode(*a, **kw)
        finally:
            attention.recording = False

    model.forward_decode_token = recorded_decode
    handles = []
    for layer in model.layers:
        prefix = f"layer.{layer.index}"
        attention_or_gdn = layer.self_attn if layer.kind == "full_attention" else layer.linear_attn
        for suffix,module in (("decoder",layer),("input_norm",layer.input_layernorm),
                              ("attention_or_gdn",attention_or_gdn),("post_attention_norm",layer.post_attention_layernorm),
                              ("mlp",layer.mlp)):
            handles.append(attention.trace_module(f"{prefix}.{suffix}",module))
        projections = (("q_proj","k_proj","v_proj","o_proj") if layer.kind == "full_attention"
                       else ("in_proj_qkv","in_proj_z","norm","out_proj"))
        for name in projections:
            handles.append(attention.trace_module(f"{prefix}.block.{name}",getattr(attention_or_gdn,name)))
    handles.extend((attention.trace_module("final_norm",model.norm),
                    attention.trace_module("lm_head",model.lm_head)))

    try:
        ref, ref_ids, ref_stats, reference_trace = collect(
            model,config,attention,name,prompt,teacher,mode="reference",blocks=144)
        print("TRACE_COMPLETE reference",flush=True)
        cur, cur_ids, cur_stats, trial_trace = collect(
            model,config,attention,name,prompt,teacher,mode="current",blocks=144)
        print("TRACE_COMPLETE current",flush=True)
    finally:
        for h in handles:
            h.remove()
        model.forward_decode_token = forward_decode
    assert ref_ids == teacher[1:]
    assert all(torch.equal(x,y) for x,y in zip(ref[:-1],cur[:-1],strict=True))
    assert not any(m.reference_calls for m in linears)
    assert reference_trace.keys() == trial_trace.keys()
    assert len([k for k in reference_trace if k.endswith(".decoder.output")]) == 64
    assert torch.equal(reference_trace["lm_head.output"].flatten(),ref[-1])
    assert torch.equal(trial_trace["lm_head.output"].flatten(),cur[-1])
    report["prompt_ids"] = prompt
    report["teacher_ids"] = teacher
    report["output_index"] = 25
    report["target_position"] = attention.target_position
    report["graph"] = {"reference":ref_stats,"current":cur_stats}
    report["comparison"] = compare(ref[-1],cur[-1],ref_ids[-1],cur_ids[-1],teacher[-1])
    report["layer_types"] = list(config.layer_types)
    report["attention_layer_ids"] = list(config.attention_layers)

    def stats(a,b):
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        delta = (a-b).double()
        return dict(shape=list(a.shape),max_abs=float(delta.abs().max()),
                    max_index=int(delta.abs().reshape(-1).argmax()),exact=torch.equal(a,b),
                    different=int(delta.count_nonzero()),reference_absmax=float(a.abs().max()),
                    relative_l2=float(delta.norm()/max(float(a.double().norm()),1e-12)))

    report["tensors"] = {key: stats(a,trial_trace[key]) for key,a in reference_trace.items()}
    report["attention_direct"] = {
      key:stats(trial_trace[key],trial_trace[key.replace(".selected",".at_same_input_compact")])
      for key in trial_trace if key.startswith("attention.") and key.endswith(".selected")
    }
    report["complete"] = True
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print("FLASH_LAYERS_COMPLETE",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for arg in ("model","prompt-artifact","baseline","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        main(args)
