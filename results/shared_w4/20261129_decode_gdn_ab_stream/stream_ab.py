"""Pair single- and dual-stream GDN Decode on one 27B Shared-W4 model."""

import argparse
from contextlib import contextmanager
import json
from math import ceil
from pathlib import Path
from statistics import median

import torch

from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.models.qwen3_5.model import GatedDeltaNet
from mini_llm.ops.int4_linear import Int4Linear
from model_ab import compare_rows, prepare_model, request
from raw_decode import FIRST, NEW_TOKENS, metrics, save
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


@contextmanager
def auxiliary_gates(model, stream):
    layers = [layer for layer in model.modules() if isinstance(layer, GatedDeltaNet)]
    assert len(layers) == 48
    assert all(layer._decode_ab_stream is None and layer.stacked_ab is not None and layer.fuse_ab_gates
               for layer in layers)
    originals = [(layer, layer._fused_decode_gates) for layer in layers]
    launches = dict(warmup=0, capture=0)

    def checked(x, original):
        assert torch.cuda.current_stream(x.device) == stream
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "warmup"
        launches[phase] += 1
        return original(x)

    try:
        for layer, fn in originals:
            layer._decode_ab_stream = stream
            layer._fused_decode_gates = lambda x, original=fn: checked(x, original)
        yield launches
    finally:
        for layer, _ in originals:
            layer._decode_ab_stream = None
            del layer._fused_decode_gates


def make_engine(model, cfg, length):
    blocks = ceil((length + NEW_TOKENS - 1) / 16)
    engine = assemble_hybrid_engine(model, cfg, block_size=16, num_blocks=blocks, max_num_batched_tokens=128)
    engine.model_runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, reuse=True)
    return engine


def profile_request(engine, ids):
    runner = engine.model_runner
    execute = runner.execute_graph_decode
    launches = 0

    def capture(batch, sampling_params=None):
        nonlocal launches
        # First Replay produces output #2. The 33rd Replay produces #34.
        launches += 1
        if launches == FIRST:
            torch.cuda.cudart().cudaProfilerStart()
        outputs = execute(batch, sampling_params)
        if launches == FIRST + 31:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return outputs

    runner.execute_graph_decode = capture
    try:
        row, _ = request(engine, "repeat128", ids, False)
    finally:
        runner.execute_graph_decode = execute
    assert launches == NEW_TOKENS - 1
    return row


def run_case(model, cfg, context, ids, expected, save_case):
    control = make_engine(model, cfg, len(ids))
    candidate = make_engine(model, cfg, len(ids))
    auxiliary = torch.cuda.Stream()
    try:
        base_seed, base_logits = request(control, context, ids, True, diagnostic=True)
        with auxiliary_gates(model, auxiliary) as launches:
            stream_seed, stream_logits = request(candidate, context, ids, True, diagnostic=True)
        assert launches == {"warmup": 96, "capture": 48}
        assert base_seed["token_ids"] == expected
        first_diff = next((i for i, (a, b) in enumerate(zip(expected, stream_seed["token_ids"], strict=True), 1)
                           if a != b), None)
        count = NEW_TOKENS - 1 if first_diff is None else first_diff - 1
        assert len(base_logits) == len(stream_logits) == NEW_TOKENS - 1
        errors = compare_rows(base_logits[:count], stream_logits[:count])
        equal = sum(row["mismatches"] == 0 for row in errors)
        del base_logits, stream_logits
        result = dict(input_ids=ids, baseline=base_seed, candidate=stream_seed,
                      capture_aux_launches=launches, first_differing_output=first_diff,
                      bitwise_logits=equal, shared_decode_logits=errors, pairs=[])
        save_case(result)
        print("GDN_AB_STREAM_DIAGNOSTIC", context, equal, first_diff, flush=True)
        if equal != NEW_TOKENS - 1 or first_diff is not None:
            return False

        arms = {"baseline": control, "candidate": candidate}
        for key, engine in arms.items():
            warm, _ = request(engine, context, ids, False)
            assert warm["token_ids"] == expected, key
        for index in range(6):
            pair = {}
            order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
            for key in order:
                trial, _ = request(arms[key], context, ids, False)
                assert trial["token_ids"] == expected
                trial.update(metrics(trial["timestamps_ns"]))
                pair[key] = trial
            result["pairs"].append(pair)
            print("GDN_AB_STREAM_PAIR", context, index + 1, [pair[key]["tpot_ms"] for key in order], flush=True)
            save_case(result)
        result["median_tpot_ms"] = {key: median(pair[key]["tpot_ms"] for pair in result["pairs"]) for key in arms}
        drops = [100 * (1 - pair["candidate"]["tpot_ms"] / pair["baseline"]["tpot_ms"]) for pair in result["pairs"]]
        result.update(paired_drops_pct=drops, paired_drop_pct=median(drops), wins=sum(drop > 0 for drop in drops))
        save_case(result)
        return True
    finally:
        control.model_runner.clear_decode_graph_cache()
        candidate.model_runner.clear_decode_graph_cache()


@torch.inference_mode()
def run(args):
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    baseline = json.loads(args.baseline.read_text())
    assert baseline["complete"] and baseline["attention"] == "paged_k8_sm120"
    assert baseline["model_sha256"] == MODEL_SHA and baseline["config_sha256"] == CONFIG_SHA
    assert baseline["timed_output_boundary"] == [33, 240]
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.cuda.reset_peak_memory_stats()
    model, cfg, loaded = prepare_model(args.model, weights)
    assert loaded == baseline["loaded"]
    report = dict(complete=False, profile=args.profile, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  attention="paged_k8_sm120", loaded=loaded, cases={},
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), timed_output_boundary=[33, 240])
    save(args.output, report)

    if args.profile:
        ids = baseline["prompts"]["repeat128"]
        expected = baseline["cases"]["repeat128"]["trials"][0]["token_ids"]
        engine = make_engine(model, cfg, len(ids))
        auxiliary = torch.cuda.Stream()
        try:
            with auxiliary_gates(model, auxiliary) as launches:
                seed, _ = request(engine, "repeat128", ids, True)
            assert launches == {"warmup": 96, "capture": 48} and seed["token_ids"] == expected
            trial = profile_request(engine, ids)
            assert trial["token_ids"] == expected
            report["cases"]["repeat128"] = dict(input_ids=ids, captured=trial, capture_aux_launches=launches)
        finally:
            engine.model_runner.clear_decode_graph_cache()
    else:
        for context, ids in baseline["prompts"].items():
            expected = baseline["cases"][context]["trials"][0]["token_ids"]

            def save_case(value):
                report["cases"][context] = value
                save(args.output, report)

            if not run_case(model, cfg, context, ids, expected, save_case):
                report.update(complete=True, numeric_gate_passed=False)
                save(args.output, report)
                return
        report["numeric_gate_passed"] = True

    assert all(module.reference_calls == 0 for module in model.modules() if isinstance(module, Int4Linear))
    report.update(complete=True, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    save(args.output, report)
    print("GDN_AB_STREAM_MODEL_COMPLETE", flush=True)


if __name__ == "__main__":
    args_parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "baseline", "output"):
        args_parser.add_argument("--" + name, type=Path, required=True)
    args_parser.add_argument("--profile", action="store_true")
    options = args_parser.parse_args()
    if options.output.exists():
        args_parser.error(f"Output already exists: {options.output}")
    torch.set_num_threads(4)
    run(options)
