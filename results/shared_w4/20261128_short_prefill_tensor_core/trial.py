"""Compare short-Prefill MLP candidates on the same warmed single-slot runner."""

import argparse
import json
from statistics import median
import time
from pathlib import Path

import numpy as np
import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from torch.nn import functional as F
from unpack import unpack
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


@torch.inference_mode()
def main(args):
    model_file, _ = verified_inputs(args.model, args.prompt_artifact)
    config = Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(
        model, model_file, "cuda", expected_linears=496,
        linear_backend="cuda", gemm_backend="ordered_prefill_gdn_ab",
    )
    assert loaded == dict(packed_linears=496, dense_parameters=355, consumed_tensor_keys=1843)
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up()
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True

    engine = assemble_hybrid_engine(model, config, max_num_batched_tokens=128)
    params = SamplingParams(temperature=0)
    with np.load(args.corpus, allow_pickle=False) as corpus:
        prompts = {
            "math49": corpus["math"].reshape(-1)[128:177].tolist(),
            "wiki97": corpus["wikitext2"].reshape(-1)[512:609].tolist(),
        }
    assert list(map(len, prompts.values())) == [49, 97]

    runner = engine.model_runner
    runner.enable_decode_graph(max_blocks=10, warmup_steps=1, reuse=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    targets = [layer for module in model.modules() if isinstance(module, MLP)
               for layer in (module.gate_proj, module.up_proj, module.down_proj)]
    assert len(targets) == 192 and all(isinstance(layer, Int4Linear) for layer in targets)
    candidate = False
    applied = 0

    def forward(layer, original, x, **kwargs):
        nonlocal applied
        rows = x.numel() // layer.in_features
        if not candidate or rows not in (49, 97):
            return original(x, **kwargs)
        assert layer.bias is None and x.dtype == torch.bfloat16 and not kwargs.get("raw_gemv")
        out = F.linear(x.reshape(rows, layer.in_features), unpack(
            layer.qweight, layer.scale, layer.minimum))
        applied += 1
        layer.gemm_calls += 1
        return out.reshape(*x.shape[:-1], layer.out_features)

    for layer in targets:
        original = layer.forward
        layer.forward = lambda x, layer=layer, original=original, **kwargs: forward(layer, original, x, **kwargs)
    report = dict(complete=False, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  prompts=prompts, loaded=loaded, trials=[], diagnostics={}, pairs={})
    collected = []
    original_check = runner._check_logits

    def check(logits):
        original_check(logits)
        if runner.check_finite:
            collected.append(logits.reshape(-1, logits.shape[-1])[-1].float().cpu())

    runner._check_logits = check
    assert not args.output.exists()

    def record(name, proposed, diagnostic, seed=False):
        nonlocal candidate, applied
        candidate = proposed
        applied = 0
        runner.check_finite = diagnostic
        collected.clear()
        seq = Sequence(len(report["trials"]), name, prompts[name].copy(), max_new_tokens=20)
        first_graph = int(seed)
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine.add_request(seq)
        marks = []
        while not seq.is_finished:
            engine.step(params)
            marks.append(1000 * (time.perf_counter() - start))
            assert len(marks) <= 20
        torch.cuda.synchronize()
        after = runner.decode_graph_stats
        graph = {key: after[key] - before[key] for key in after}
        assert len(seq.output_token_ids) == len(marks) == 20
        assert (graph["captures"], graph["reuses"], graph["replays"], graph["eager_fallbacks"]) == (
            first_graph, 1-first_graph, 19, 1)
        assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                    or engine.scheduler.block_manager.used_block_ids)
        assert len(collected) == (20 if diagnostic else 0)
        assert applied == (192 if candidate else 0)
        assert all(not m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
        row = dict(prompt=name, candidate=candidate, diagnostic=diagnostic, seed=seed,
                   token_ids=seq.output_token_ids, graph=graph, applied_projections=applied,
                   ttft_ms=marks[0], steady_tpot_ms=(marks[-1]-marks[1])/18,
                   total_ms=marks[-1], peak_bytes=torch.cuda.max_memory_allocated())
        report["trials"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return row, list(collected)

    try:
        record("math49", False, True, seed=True)
        diagnostic_tokens = {}
        for name in prompts:
            baseline, left = record(name, False, True)
            proposed, right = record(name, True, True)
            diagnostic_tokens[name] = {False: baseline["token_ids"], True: proposed["token_ids"]}
            steps = []
            for index, (a, b) in enumerate(zip(left, right)):
                assert a.shape == b.shape == (config.vocab_size,)
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                x, y = a.double(), b.double()
                delta = x-y
                top_a, top_b = a.argmax().item(), b.argmax().item()
                assert (top_a, top_b) == (baseline["token_ids"][index], proposed["token_ids"][index])
                steps.append(dict(max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/x.norm()).item(),
                                  argmax=[top_a, top_b], bitwise_equal=torch.equal(a,b)))
                if top_a != top_b:
                    break
            report["diagnostics"][name] = dict(all_finite=True,
                sequence_equal=baseline["token_ids"] == proposed["token_ids"], same_context=steps)
        runner.clear_decode_graph_cache()
        record("math49", False, False, seed=True)
        for name in prompts:
            pairs = []
            for i in range(6):
                pair = [record(name, arm, False)[0]
                        for arm in ((False, True) if i%2 == 0 else (True, False))]
                baseline, proposed = sorted(pair, key=lambda row: row["candidate"])
                assert all(row["token_ids"] == diagnostic_tokens[name][row["candidate"]] for row in pair)
                pairs.append(dict(baseline=baseline, candidate=proposed))
            report["pairs"][name] = {}
            for key in ("ttft_ms", "steady_tpot_ms", "total_ms"):
                old = [row["baseline"][key] for row in pairs]
                new = [row["candidate"][key] for row in pairs]
                drops = [100*(1-b/a) for a,b in zip(old,new)]
                report["pairs"][name][key] = dict(baseline_median=median(old),
                    candidate_median=median(new), paired_drop_pct=median(drops),
                    paired_drops_pct=drops, wins=sum(drop > 0 for drop in drops))
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        runner.clear_decode_graph_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompt-artifact", "corpus", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    main(parser.parse_args())
