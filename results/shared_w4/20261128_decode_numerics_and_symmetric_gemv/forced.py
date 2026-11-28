"""Diagnose the first real Decode divergence with matched Graph input tokens."""
import argparse
import json
from math import ceil
from pathlib import Path

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from paged_split import SplitPagedAttention
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


class ShadowAttention(GraphPagedAttentionBackend):
    """Return SDPA output; retain a candidate result from identical layer input."""

    def __init__(self):
        self.split = SplitPagedAttention()
        self.pairs = {}

    def _decode_attention(self, q, k, v, layer_idx, metadata, kv_cache):
        ref = super()._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        alt = self.split._decode_attention(q, k, v, layer_idx, metadata, kv_cache)
        self.pairs[layer_idx] = ref, alt
        return ref


def compare(a, b):
    a, b = a.double(), b.double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = a - b
    return dict(max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/a.norm()).item(),
                exact=torch.equal(a,b))


def top(a):
    values, ids = a.topk(2)
    return dict(argmax=a.argmax().item(), ids=ids.tolist(), values=values.tolist(), margin=(values[0]-values[1]).item())


def main(args):
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    base, candidate = (json.loads(p.read_text()) for p in (args.baseline, args.candidate))
    assert base["complete"] and candidate["complete"]
    assert base["prompts"] == candidate["prompts"]
    assert all(base[k] == candidate[k] == expected for k,expected in
               (("model_sha256",MODEL_SHA),("config_sha256",CONFIG_SHA)))

    config = Qwen35Config.from_path(args.model)
    attention = GraphPagedAttentionBackend()
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, attention)
    loaded = load_linears_and_dense(model, weights, "cuda", expected_linears=496,
        linear_backend="cuda", gemm_backend="ordered_prefill_gdn_ab")
    assert loaded == base["loaded"] == candidate["loaded"]
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up()
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    layers = [layer.self_attn for layer in model.layers if layer.kind == "full_attention"]
    assert len(layers) == 16
    params = SamplingParams(temperature=0)
    report = dict(complete=False, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cases={})

    for name, prompt in base["prompts"].items():
        expected = base["cases"][name]["trials"][0]["token_ids"]
        historical = candidate["cases"][name]["trials"][0]["token_ids"]
        teacher = expected[:64]
        blocks = ceil((len(prompt)+len(expected)-1)/16)
        assert blocks == base["cases"][name]["graph_blocks"]
        engine = assemble_hybrid_engine(model, config, block_size=16, num_blocks=blocks,
                                        max_num_batched_tokens=128)
        runner = engine.model_runner
        runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=False)
        # Keep capture identical to steady timing. Check finite values only
        # after the copied diagnostic logits are on the host.
        runner.check_finite = False
        execute = runner.execute_graph_decode
        captured_logits = []

        def capture_logits(batch, sampling_params=None):
            logits,tokens = execute(batch,sampling_params)
            captured_logits.append(logits)
            return logits,tokens

        runner.execute_graph_decode = capture_logits

        def request(backend, index):
            for layer in layers:
                layer.backend = backend
            seq = Sequence(index,name,prompt.copy(),max_new_tokens=len(teacher))
            before = runner.decode_graph_stats.copy()
            engine.add_request(seq)
            logits, actual, shadows = [], [], []
            while not seq.is_finished:
                result = engine.step(params)["sampled_tokens"]
                if not result:
                    assert not captured_logits
                    continue
                sampled = result[seq.seq_id]
                actual.append(sampled)
                row = None
                if captured_logits:
                    assert len(captured_logits)==1
                    row = captured_logits.pop().reshape(-1,config.vocab_size)[-1].float().cpu()
                    assert row.argmax().item() == sampled and torch.isfinite(row).all()
                    if isinstance(backend,ShadowAttention):
                        assert len(backend.pairs)==16
                        shadows.append({str(i):compare(a.cpu(),b.cpu()) for i,(a,b) in backend.pairs.items()})
                logits.append(row)

                # Feed the identical CPU sequence on the next replay. Reset
                # Graph feedback so its original sampled token is not reused.
                seq.output_token_ids[-1] = teacher[len(actual)-1]
                if not seq.is_finished:
                    session = runner._graph_sessions.get(seq.seq_id)
                    if session is not None:
                        session.invalidate_feedback()
            stats = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert seq.output_token_ids == teacher and len(actual)==len(teacher)
            assert (stats["captures"],stats["replays"],stats["eager_fallbacks"]) == (
                1,len(teacher)-1,ceil(len(prompt)/128))
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert all(not m.reference_calls for m in model.modules() if isinstance(m,Int4Linear))
            return actual,logits,shadows,stats

        old,old_logits,_,old_stats = request(attention,0)
        new,new_logits,_,new_stats = request(SplitPagedAttention(),1)
        shadow,shadow_logits,layer_errors,shadow_stats = request(ShadowAttention(),2)
        assert old_logits[0] is new_logits[0] is shadow_logits[0] is None
        assert old[0] == new[0] == shadow[0] == teacher[0]
        same_context = []
        for step,(a,b,c,errors) in enumerate(zip(old_logits[1:],new_logits[1:],shadow_logits[1:],layer_errors,strict=True),2):
            assert torch.equal(a,c), (name,step,"shadow perturbs original output")
            candidate_top = top(b)
            original_top = top(a)
            aa,bb = a.double().log_softmax(-1),b.double().log_softmax(-1)
            target = teacher[step-1]
            cmp = compare(a,b)
            same_context.append(dict(output=step, old=original_top,candidate=candidate_top,
                old_at_candidate=a[candidate_top["ids"][0]].item(),
                candidate_at_old=b[original_top["ids"][0]].item(),
                logit_error=cmp, nll_delta=(aa[target]-bb[target]).item(),
                kl=(aa.exp()*(aa-bb)).sum().item(), isolated_layer_errors=errors))
        report["cases"][name] = dict(prompt=prompt, teacher=teacher, expected_greedy=expected[:len(teacher)],
            historical_split_greedy=historical[:len(teacher)], block_count=blocks,
            actual_original=old, actual_split=new, actual_shadow=shadow, comparison=same_context,
            stats=dict(original=old_stats, split=new_stats, shadow=shadow_stats))
        print(f"FORCED_COMPLETE {name}",flush=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

    report["complete"] = True
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model","prompt-artifact","baseline","candidate","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(args)
