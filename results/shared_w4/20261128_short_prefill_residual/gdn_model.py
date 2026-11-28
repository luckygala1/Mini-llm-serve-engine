"""Measure only the exact GDN tile changes on top of the short MLP experiment."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
import numpy as np

from short_prefill import Experiment, write
from mini_llm.engine.sequence import Sequence
from mini_llm.ops.int4_linear import Int4Linear, gemm_kernel_for_rows


def run(args):
    exp = Experiment(args)
    exp.enabled = True
    runner = exp.engine.model_runner
    runner.enable_decode_graph(max_blocks=10, warmup_steps=1, reuse=True)
    modes = {
        49: {"in_proj_z": ("ordered_mlp_tiled", "ordered_bm32_bn32")},
        97: {
            "in_proj_z": ("ordered_mlp_tiled", "ordered_bm32_bn32"),
            "in_proj_qkv": ("ordered_qo_tiled", "ordered_bm64_bn32"),
            "out_proj": ("ordered_qo_tiled", "ordered_bm64_bn32"),
        },
    }
    group = {r: [] for r in modes[97]}
    for name, module in exp.model.named_modules():
        prefix, _, role = name.rpartition(".")
        if prefix.endswith(".linear_attn") and role in group:
            assert isinstance(module, Int4Linear) and module.group_size == 128 and module.backend == "cuda"
            group[role].append((module, module.gemm_backend))
    assert all(len(arms) == 48 for arms in group.values())
    with np.load(args.corpus, allow_pickle=False) as corpus:
        prompts = {
            "math49": corpus["math"].reshape(-1)[128:177].tolist(),
            "wiki97": corpus["wikitext2"].reshape(-1)[512:609].tolist(),
        }
    previous = json.loads(args.prior.read_text())
    assert prompts == previous["prompts"]
    assert all(exp.report[k] == previous[k] for k in ("model_sha256","config_sha256","loaded"))

    collected = []
    old_check = runner._check_logits

    def check(value):
        old_check(value)
        if runner.check_finite:
            collected.append(value.reshape(-1, value.shape[-1])[-1].float().cpu())

    runner._check_logits = check
    result = dict(exp.report, prompts=prompts, routes=modes, diagnostics={}, trials=[], pairs={}, complete=False)

    def trial(name, candidate, diagnostic=False, seed=False):
        ids = prompts[name]
        runner.check_finite = diagnostic
        collected.clear()
        expected = {}
        for role, layers in group.items():
            choice = modes[len(ids)].get(role) if candidate else None
            for layer, initial in layers:
                layer.gemm_backend = choice[0] if choice else initial
                actual = gemm_kernel_for_rows(layer.gemm_backend, len(ids))
                original = gemm_kernel_for_rows(initial, len(ids))
                assert (actual == choice[1] and actual != original) if choice else actual == original
                expected[layer] = layer.gemm_calls
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        # Record the same CPU-visible token boundary used by the shared-W4 A/B.
        start = time.perf_counter()
        seq = Sequence(exp.seq_id, name, ids.copy(), max_new_tokens=20)
        exp.seq_id += 1
        exp.applied = 0
        exp.engine.add_request(seq)
        marks = []
        for _ in range(20):
            exp.engine.step(exp.params)
            marks.append((time.perf_counter() - start) * 1000)
        torch.cuda.synchronize()
        assert seq.is_finished and len(seq.output_token_ids) == 20 and exp.applied == 192
        assert all(layer.gemm_calls - count == 1 for layer,count in expected.items())
        assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                    or exp.engine.scheduler.block_manager.used_block_ids)
        assert all(not m.reference_calls for m in exp.model.modules() if isinstance(m, Int4Linear))
        graph = {k: v-before[k] for k,v in runner.decode_graph_stats.items()}
        assert tuple(graph[k] for k in ("captures","reuses","replays","eager_fallbacks")) == (
            int(seed), int(not seed), 19, 1)
        assert len(collected) == (20 if diagnostic else 0)
        row = dict(prompt=name, candidate=candidate, diagnostic=diagnostic, seed=seed,
                   token_ids=seq.output_token_ids, graph=graph, ttft_ms=marks[0],
                   total_ms=marks[-1], steady_tpot_ms=(marks[-1]-marks[1])/18,
                   peak_bytes=torch.cuda.max_memory_allocated())
        matches = [v for v in previous["trials"] if v["candidate"] and v["prompt"] == name]
        assert matches and all(t["token_ids"] == row["token_ids"] for t in matches)
        result["trials"].append(row)
        write(args.output, result)
        return row, list(collected)

    try:
        trial("math49", False, diagnostic=True, seed=True)
        for name in prompts:
            _, a = trial(name, False, diagnostic=True)
            _, b = trial(name, True, diagnostic=True)
            assert len(a) == len(b) == 20
            assert all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(a,b,strict=True))
            result["diagnostics"][name] = dict(finite=True, bitwise_equal_steps=len(a))
        runner.clear_decode_graph_cache()
        trial("math49", False, seed=True)
        for name in prompts:
            pairs = []
            for i in range(8):
                values = [trial(name, candidate)[0]
                          for candidate in ((False, True) if i%2==0 else (True, False))]
                pairs.append(sorted(values, key=lambda row: row["candidate"]))
            summary = {}
            for key in ("ttft_ms","total_ms","steady_tpot_ms"):
                old, new = [a[key] for a,_ in pairs], [b[key] for _,b in pairs]
                drops = [100*(1-b/a) for a,b in zip(old,new)]
                summary[key] = dict(old=median(old), new=median(new),
                    median_paired_drop_pct=median(drops), drops_pct=drops,
                    wins=sum(x>0 for x in drops))
            result["pairs"][name] = summary
        result["complete"] = True
        write(args.output, result)
    finally:
        runner.clear_decode_graph_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompt-artifact", "corpus", "prior", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        torch.set_num_threads(4)
        run(args)
