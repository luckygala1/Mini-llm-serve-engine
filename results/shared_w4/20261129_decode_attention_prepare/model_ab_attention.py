"""Whole-model, bitwise-gated Attention preparation on two archived workloads."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import torch

from mini_llm.models.qwen3_5.model import GatedDeltaNet, PagedAttention
from mini_llm.ops.int4_linear import Int4Linear
from qkv_prepare import prepare
from stream_ab import compare_rows, make_engine, metrics, prepare_model, request
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def profile_request(engine, name, ids):
    runner = engine.model_runner
    old = runner.execute_graph_decode
    launches = 0

    def capture(batch, sampling_params=None):
        nonlocal launches
        launches += 1
        if launches == 33:
            torch.cuda.cudart().cudaProfilerStart()
        result = old(batch, sampling_params)
        if launches == 64:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return result

    runner.execute_graph_decode = capture
    try:
        row, _ = request(engine, name, ids, False)
    finally:
        runner.execute_graph_decode = old
    assert launches == 255
    return row


def run_case(model, cfg, base, name, mode, result, save, profile):
    ids = base["prompts"][name]
    expected = base["cases"][name]["trials"][0]["token_ids"]
    arms = {k: make_engine(model, cfg, len(ids), ab_stream=True) for k in ("control", "candidate")}
    layers = [m for m in model.modules() if isinstance(m, PagedAttention)]
    assert len(layers) == 16 and all(m.prepare_decode_qkv is None for m in layers)
    calls = {"warmup": 0, "capture": 0}

    def use(y, q_weight, k_weight, cos, sin, eps):
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "warmup"
        calls[phase] += 1
        return prepare(y, q_weight, k_weight, cos, sin, eps, native_stats=mode == "native_stats")

    try:
        a, logits_a = request(arms["control"], name, ids, True, diagnostic=True)
        assert a["token_ids"] == expected
        try:
            for layer in layers:
                layer.prepare_decode_qkv = use
            b, logits_b = request(arms["candidate"], name, ids, True, diagnostic=True)
        finally:
            for layer in layers:
                layer.prepare_decode_qkv = None
        assert calls == {"warmup": 32, "capture": 16}
        first_diff = next((i for i, (x, y) in enumerate(zip(expected, b["token_ids"], strict=True), 1)
                           if x != y), None)
        compared = 255 if first_diff is None else first_diff - 1
        diff = compare_rows(logits_a[:compared], logits_b[:compared])
        del logits_a, logits_b
        exact = sum(row["mismatches"] == 0 for row in diff)
        passed = exact == 255 and first_diff is None
        result.update(control=a, candidate=b, dispatch_counts=calls, bitwise_logits=exact,
                      first_differing_output=first_diff, numeric_gate=passed, logits=diff, pairs=[])
        save()
        print("ATTENTION_PREPARE_MODEL_DIAGNOSTIC", mode, name, exact, first_diff, flush=True)
        if not passed:
            return False

        if profile:
            result["profiles"] = {}
            for label, engine in arms.items():
                row = profile_request(engine, name, ids)
                assert row["token_ids"] == expected
                result["profiles"][label] = row
                save()
                print("ATTENTION_PREPARE_PROFILE", label, flush=True)
            return True

        for engine in arms.values():
            row, _ = request(engine, name, ids, False)
            assert row["token_ids"] == expected
        for i in range(6):
            order = ("control", "candidate") if i % 2 == 0 else ("candidate", "control")
            pair = {}
            for label in order:
                row, _ = request(arms[label], name, ids, False)
                assert row["token_ids"] == expected
                row.update(metrics(row["timestamps_ns"]))
                pair[label] = row
            result["pairs"].append(pair)
            print("ATTENTION_PREPARE_MODEL_PAIR", mode, name, i + 1,
                  [pair[label]["tpot_ms"] for label in order], flush=True)
            save()
        drops = [100 * (1 - pair["candidate"]["tpot_ms"] / pair["control"]["tpot_ms"])
                 for pair in result["pairs"]]
        result.update(paired_drops_pct=drops, paired_drop_pct=median(drops),
                      wins=sum(d > 0 for d in drops),
                      median_tpot_ms={label: median(pair[label]["tpot_ms"] for pair in result["pairs"])
                                      for label in arms})
        save()
        return True
    finally:
        if sys.exc_info()[0] is None:
            for engine in arms.values():
                engine.model_runner.clear_decode_graph_cache()


@torch.inference_mode()
def run(args):
    micro = json.loads(args.probe.read_text())
    base = json.loads(args.baseline.read_text())
    assert base["complete"] and base["fused_gdn_conv_pack"] and base["gdn_ab_stream"]
    assert base["model_sha256"] == MODEL_SHA and base["config_sha256"] == CONFIG_SHA
    assert base["timed_output_boundary"] == [33, 240] and micro["eligible"]
    assert torch.cuda.get_device_capability() == (12, 0)
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    model, cfg, loaded = prepare_model(args.model, weights)
    assert loaded == base["loaded"] and cfg.rotary_dim == micro["rotary_dim"] == 64
    for layer in model.modules():
        if isinstance(layer, GatedDeltaNet):
            layer.prepare_fused_decode_conv_pack()
    report = dict(complete=False, profile=args.profile, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  loaded=loaded, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  timed_output_boundary=base["timed_output_boundary"], trials={}, selected_mode=None)
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        tmp.replace(args.output)

    modes = [args.mode] if args.profile else micro["eligible"]
    names = ("repeat128",) if args.profile else ("repeat128", "wiki2048")
    for mode in modes:
        assert mode in micro["eligible"]
        passed = True
        results = {}
        report["trials"][mode] = results
        for name in names:
            result = dict(input_ids=base["prompts"][name])
            results[name] = result
            passed = run_case(model, cfg, base, name, mode, result, save, args.profile) and passed
        if passed:
            report["selected_mode"] = mode
            break
    assert all(m.reference_calls == 0 for m in model.modules() if isinstance(m, Int4Linear))
    report.update(complete=True, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    save()
    print("ATTENTION_PREPARE_MODEL_COMPLETE", report["selected_mode"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "baseline", "probe", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--mode", choices=("fused", "native_stats"))
    args = parser.parse_args()
    if args.profile != bool(args.mode) or args.output.exists() or args.output.with_suffix(".tmp").exists():
        parser.error("Choose a new output and supply --mode only with --profile")
    torch.set_num_threads(4)
    run(args)
