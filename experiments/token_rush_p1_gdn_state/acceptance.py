"""Measure gdn fusion on accepted Shared-W4 Decode workloads."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "results/shared_w4"
sys.path[:0] = [str(ROOT / "benchmark/external_engines")] + [
    str(SHARED / name) for name in (
        "20261129_decode_gdn_ab_stream", "20261129_decode_gateup_cta",
        "20261129_decode_paged_k8_integrated", "20261129_decode_same_batch",
    )
]

from mini_llm.models.qwen3_5.model import GatedDeltaNet, PagedAttention
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.ops.gdn_inplace_state import load_inplace_recurrent
from raw_decode import FIRST, LAST, NEW_TOKENS, metrics
from stream_ab import compare_rows, make_engine, prepare_model, request
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def profile_request(engine, context, ids):
    runner = engine.model_runner
    execute = runner.execute_graph_decode
    launches = 0

    def instrument(batch, sampling_params=None):
        nonlocal launches
        launches += 1
        if launches == FIRST:
            torch.cuda.cudart().cudaProfilerStart()
        result = execute(batch, sampling_params)
        if launches == FIRST + 31:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return result

    runner.execute_graph_decode = instrument
    try:
        row, _ = request(engine, context, ids, False)
    finally:
        runner.execute_graph_decode = execute
    assert launches == NEW_TOKENS - 1
    return row


def run_case(model, cfg, layers, context, ids, expected, result, checkpoint, profile, enable):
    engines = {arm: make_engine(model, cfg, len(ids), ab_stream=True) for arm in ("control", "candidate")}
    results = {}
    logits = []
    try:
        for arm, engine in engines.items():
            for layer in layers:
                enable(layer, arm == "candidate")
            row, values = request(engine, context, ids, True, diagnostic=not profile)
            results[arm] = row
            logits.append(values)
        for layer in layers:
            enable(layer, False)
        result.update(seeds=results, tokens_match={arm: row["token_ids"] == expected for arm, row in results.items()})
        if profile:
            assert all(result["tokens_match"].values())
            result["profiles"] = {arm: profile_request(engine, context, ids) for arm, engine in engines.items()}
            assert all(row["token_ids"] == expected for row in result["profiles"].values())
            return
        if not all(result["tokens_match"].values()):
            checkpoint()
            return
        errors = compare_rows(*logits)
        del logits
        assert len(errors) == NEW_TOKENS - 1
        result["bitwise_logits"] = sum(row["mismatches"] == 0 for row in errors)
        result["logits"] = errors
        result["numeric_gate"] = result["bitwise_logits"] == NEW_TOKENS - 1
        checkpoint()
        if not result["numeric_gate"]:
            return
        for engine in engines.values():
            warm, _ = request(engine, context, ids, False)
            assert warm["token_ids"] == expected
        result["pairs"] = []
        for index in range(6):
            pair = {}
            order = ("control", "candidate") if index % 2 == 0 else ("candidate", "control")
            for arm in order:
                trial, _ = request(engines[arm], context, ids, False)
                assert trial["token_ids"] == expected
                trial.update(metrics(trial["timestamps_ns"]))
                times = trial["timestamps_ns"]
                trial.update(ttft_ms=times[0]/1e6, e2e_ms=times[-1]/1e6)
                pair[arm] = trial
            result["pairs"].append(pair)
            checkpoint()
            print("P1_GDN_STATE_PAIR", context, index+1, [pair[arm]["tpot_ms"] for arm in order], flush=True)
        result["summary"] = {}
        for name in ("tpot_ms", "ttft_ms", "e2e_ms"):
            a, b = ([p[arm][name] for p in result["pairs"]] for arm in ("control", "candidate"))
            changes = [1-y/x for x, y in zip(a, b, strict=True)]
            result["summary"][name] = dict(control=median(a), candidate=median(b),
                                           paired_drop=median(changes), wins=sum(x>0 for x in changes))
    finally:
        if sys.exc_info()[0] is None:
            for engine in engines.values():
                engine.model_runner.clear_decode_graph_cache()


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_capability() == (12, 0)
    assert json.loads(args.probe.read_text())["eligible"]
    base = json.loads(args.baseline.read_text())
    assert base["complete"] and base["ordered_attention_stats"] and base["fused_decode_residual_norm"]
    assert base["model_sha256"] == MODEL_SHA and base["config_sha256"] == CONFIG_SHA
    assert base["timed_output_boundary"] == [FIRST, LAST]
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    model, cfg, loaded = prepare_model(args.model, weights)
    assert loaded == base["loaded"]
    layers = []
    for layer in model.modules():
        if isinstance(layer, GatedDeltaNet):
            layer.prepare_fused_decode_conv_pack()
            layers.append(layer)
        elif isinstance(layer, PagedAttention):
            layer.prepare_fused_decode_qkv(ordered_stats=True)
    assert len(layers) == 48
    recurrent = load_inplace_recurrent()

    def enable(layer, active):
        layer.decode_recurrent_inplace = recurrent if active else None
    model.prepare_fused_decode_residual_norm()
    report = dict(complete=False, loaded=loaded, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  baseline_sha256=sha256(args.baseline), micro_sha256=sha256(args.probe),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cases={},
                  output_tokens=NEW_TOKENS, timed_output_boundary=[FIRST, LAST], profile=args.profile)
    for context in ("repeat128",) if args.profile else ("repeat128", "wiki2048"):
        ids = base["prompts"][context]
        expected = base["cases"][context]["trials"][0]["token_ids"]
        result = dict(input_ids=ids)
        report["cases"][context] = result
        run_case(model, cfg, layers, context, ids, expected, result,
                 lambda: save(args.output, report), args.profile, enable)
        save(args.output, report)
    assert all(m.reference_calls == 0 for m in model.modules() if isinstance(m, Int4Linear))
    report.update(complete=True, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save(args.output, report)
    print("P1_GDN_STATE_MODEL_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "baseline", "probe", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".tmp").exists():
        parser.error("Choose a new output")
    torch.set_num_threads(4)
    run(args)
