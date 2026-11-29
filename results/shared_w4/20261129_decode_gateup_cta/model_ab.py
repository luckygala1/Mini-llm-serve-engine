"""Pair the current K8 Decode stack with a bitwise Gate/Up CTA candidate."""

import argparse
from contextlib import contextmanager, nullcontext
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
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops import _int4_gemv_group128, int4_linear
from mini_llm.sampling_params import SamplingParams
from raw_decode import NEW_TOKENS, metrics, save
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


GATE_UP = "gemv_group128_vec4_paired_gate_up"


def select_candidate(probe):
    assert probe["complete"] and probe["shape"] == [34816, 5120]
    names = []
    rounds = len(probe["measurement_order"])
    for name in ("rows2", "rows4", "rows8", "rows2_cg", "rows4_cg"):
        rows = probe["accuracy"][name]
        timing = probe["timings"].get(name)
        if (len(rows) == 18 and all(row["fp32_bitwise_equal"] for row in rows)
                and probe["changed_input"].get(name, {}).get("fp32_bitwise_equal") and timing
                and len(timing["samples_us"]) == rounds >= 8 and timing["wins"] >= ceil(5 * rounds / 6)
                and timing["paired_drop_pct"] >= 2.0):
            names.append(name)
    return max(names, key=lambda name: probe["timings"][name]["paired_drop_pct"], default=None)


def prepare_model(directory, weights):
    config = Qwen35Config.from_path(directory)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, FusedGatherAttention(
            compact_kv=True, varlen_kv=True, paged_k8=True))
    loaded = load_linears_and_dense(model, weights, "cuda", expected_linears=496, linear_backend="cuda",
                                    gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True,
                                    paired_down=True, paired_gate_up=True, gdn_lane_pack=True, packed_lm_head=True)
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
            module.prepare_stacked_qkv_z()
            module.fuse_qkv_z = True
            module.prepare_fused_ab_gates()
            module.fuse_ab_gates = True
        if isinstance(module, PagedAttention):
            module.prepare_stacked_qkv()
            module.fuse_qkv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    return model, config, loaded


@contextmanager
def gateup_operator(candidate, calls):
    original = int4_linear.extension

    def resolve(kind):
        fallback = original(kind)
        if kind != GATE_UP:
            return fallback

        def apply(weights, scales, mins, activations, groups):
            if (weights.shape[0], activations.numel()) == (34816, 5120):
                calls.append(1)
                return candidate(weights, scales, mins, activations, groups)
            return fallback(weights, scales, mins, activations, groups)

        return apply

    int4_linear.extension = resolve
    try:
        yield
    finally:
        int4_linear.extension = original


def request(engine, context, input_ids, seed, *, candidate=None, diagnostic=False):
    runner = engine.model_runner
    original = runner.execute_graph_decode
    logits, calls = [], []

    def capture_logits(batch, sampling_params=None):
        scores, tokens = original(batch, sampling_params)
        logits.append(scores.reshape(-1, scores.shape[-1])[-1].contiguous().cpu())
        return scores, tokens

    params = SamplingParams(temperature=0)
    seq = Sequence(0, context, input_ids.copy(), max_new_tokens=NEW_TOKENS)
    before = runner.decode_graph_stats.copy()
    runner.execute_graph_decode = capture_logits if diagnostic else original
    start = perf_counter_ns()
    engine.add_request(seq)
    stamps = []
    route = gateup_operator(candidate, calls) if candidate else nullcontext()
    try:
        with route:
            while not seq.is_finished:
                tokens = engine.step(params)["sampled_tokens"]
                stamps.extend([perf_counter_ns() - start] * len(tokens))
    finally:
        runner.execute_graph_decode = original
    stats = {key: value - before[key] for key, value in runner.decode_graph_stats.items()}
    assert len(stamps) == NEW_TOKENS
    assert [stats[key] for key in ("captures", "reuses", "replays", "eager_fallbacks", "discarded_tokens")] == [
        int(seed), int(not seed), NEW_TOKENS - 1, ceil(len(input_ids) / 128), 0]
    assert len(calls) == (192 if candidate and seed else 0)
    assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                or engine.scheduler.block_manager.used_block_ids)
    return dict(token_ids=seq.output_token_ids, graph=stats, capture_candidate_calls=len(calls),
                timestamps_ns=stamps), logits


def compare_rows(baseline, candidate):
    errors = []
    for a, b in zip(baseline, candidate, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        different = int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
        entry = dict(mismatches=different, max_abs=0.0, relative_l2=0.0)
        if different:
            ref = a.double()
            delta = ref - b.double()
            entry.update(max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / ref.norm()))
        errors.append(entry)
    return errors


@torch.inference_mode()
def run(args):
    probe = json.loads(args.probe.read_text())
    baseline = json.loads(args.baseline.read_text())
    name = select_candidate(probe)
    if name is None:
        print("GATEUP_NO_CANDIDATE_AT_MICRO_GATE", flush=True)
        return
    assert baseline["complete"] and baseline["attention"] == "paged_k8_sm120"
    assert baseline["model_sha256"] == probe["model_sha256"] == MODEL_SHA
    assert baseline["config_sha256"] == CONFIG_SHA and baseline["timed_output_boundary"] == [33, 240]
    assert probe["production_so_sha256"] == sha256(Path(_int4_gemv_group128.__file__))
    candidate_path = Path(probe["candidate_so_path"])
    assert probe["candidate_so_sha256"] == sha256(candidate_path)
    spec = spec_from_file_location("gateup_cta_probe", candidate_path)
    ext = module_from_spec(spec)
    spec.loader.exec_module(ext)
    candidate = getattr(ext, name)
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.cuda.reset_peak_memory_stats()
    model, config, loaded = prepare_model(args.model, weights)
    assert loaded == baseline["loaded"]
    report = dict(complete=False, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  production_so_sha256=probe["production_so_sha256"],
                  candidate_so_sha256=probe["candidate_so_sha256"], chosen=name,
                  attention="paged_k8_sm120", cases={}, loaded=loaded, timed_output_boundary=[33, 240])
    save(args.output, report)

    for context, ids in baseline["prompts"].items():
        expected = baseline["cases"][context]["trials"][0]["token_ids"]
        blocks = ceil((len(ids) + NEW_TOKENS - 1) / 16)
        engines = [assemble_hybrid_engine(model, config, num_blocks=blocks, max_num_batched_tokens=128)
                   for _ in range(2)]
        for engine in engines:
            engine.model_runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, reuse=True)
        arms = dict(baseline=engines[0], candidate=engines[1])
        control, control_rows = request(engines[0], context, ids, True, diagnostic=True)
        optimized, optimized_rows = request(engines[1], context, ids, True, candidate=candidate, diagnostic=True)
        assert len(control_rows) == len(optimized_rows) == NEW_TOKENS - 1
        assert control["token_ids"] == expected
        first_diff = next((i for i, (a, b) in enumerate(zip(control["token_ids"], optimized["token_ids"], strict=True), 1)
                           if a != b), None)
        shared_steps = NEW_TOKENS - 1 if first_diff is None else first_diff - 1
        errors = compare_rows(control_rows[:shared_steps], optimized_rows[:shared_steps])
        bitwise = sum(row["mismatches"] == 0 for row in errors)
        result = dict(input_ids=ids, baseline=control, candidate=optimized, first_differing_output=first_diff,
                      shared_decode_logits=errors, bitwise_logits=bitwise, pairs=[])
        report["cases"][context] = result
        save(args.output, report)
        del control_rows, optimized_rows
        print("GATEUP_CTA_MODEL_DIAGNOSTIC", context, bitwise, first_diff, flush=True)
        if first_diff is not None or bitwise != NEW_TOKENS - 1:
            report.update(numeric_gate_passed=False, complete=True)
            save(args.output, report)
            return
        for key, engine in arms.items():
            warm, _ = request(engine, context, ids, False, candidate=candidate if key == "candidate" else None)
            assert warm["token_ids"] == expected
        for index in range(4):
            pair = {}
            for key in (("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")):
                trial, _ = request(arms[key], context, ids, False, candidate=candidate if key == "candidate" else None)
                assert trial["token_ids"] == expected
                trial.update(metrics(trial["timestamps_ns"]))
                pair[key] = trial
            result["pairs"].append(pair)
            print("GATEUP_CTA_MODEL_PAIR", context, index + 1, [item["tpot_ms"] for item in pair.values()], flush=True)
            save(args.output, report)
        result["median_tpot_ms"] = {key: median(row[key]["tpot_ms"] for row in result["pairs"]) for key in arms}
        drops = [100 * (1 - pair["candidate"]["tpot_ms"] / pair["baseline"]["tpot_ms"]) for pair in result["pairs"]]
        result.update(paired_drops_pct=drops, paired_drop_pct=median(drops), wins=sum(drop > 0 for drop in drops))
        for engine in engines:
            engine.model_runner.clear_decode_graph_cache()
        del arms, engines, engine
        save(args.output, report)

    assert all(module.reference_calls == 0 for module in model.modules() if isinstance(module, int4_linear.Int4Linear))
    report.update(complete=True, numeric_gate_passed=True, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    save(args.output, report)
    print("GATEUP_CTA_MODEL_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "prompt-artifact", "baseline", "probe", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(4)
    run(args)
