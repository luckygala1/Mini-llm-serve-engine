"""Apply the GDN Conv pack experiment only while capturing its Decode Graph."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

from conv_pack import conv_pack
from mini_llm.models.qwen3_5.model import GatedDeltaNet
from mini_llm.ops.int4_linear import Int4Linear
from stream_ab import compare_rows, make_engine, metrics, prepare_model, profile_request, request
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def run_case(model, config, base, name, output, save, *, profile):
    ids = base["prompts"][name]
    expected = base["cases"][name]["trials"][0]["token_ids"]
    control = make_engine(model, config, len(ids), ab_stream=True)
    candidate = make_engine(model, config, len(ids), ab_stream=True)
    arms = {"control": control, "packed": candidate}
    gdn = [layer for layer in model.modules() if isinstance(layer, GatedDeltaNet)]
    assert len(gdn) == 48 and all(layer.decode_conv_pack is None for layer in gdn)
    calls = {"warmup": 0, "capture": 0}

    def invoke(projection, state, weight):
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "warmup"
        calls[phase] += 1
        return conv_pack(projection, state, weight)

    try:
        a, logits_a = request(control, name, ids, True, diagnostic=True)
        assert a["token_ids"] == expected
        try:
            for layer in gdn:
                layer.decode_conv_pack = invoke
            b, logits_b = request(candidate, name, ids, True, diagnostic=True)
        finally:
            for layer in gdn:
                layer.decode_conv_pack = None
        assert calls == {"warmup": 96, "capture": 48}
        differences = compare_rows(logits_a, logits_b)
        assert len(differences) == 255
        del logits_a, logits_b
        exact = sum(d["mismatches"] == 0 for d in differences)
        passed = exact == 255 and b["token_ids"] == expected
        output.update(control=a, packed=b, dispatch_counts=calls, bitwise_logits=exact,
                      numeric_gate=passed, logits=differences, pairs=[])
        save()
        print("CONV_PACK_MODEL_DIAGNOSTIC", name, exact, passed, flush=True)
        if not passed:
            return False

        if profile:
            output["profiles"] = {}
            for arm, engine in arms.items():
                row = profile_request(engine, ids)
                assert row["token_ids"] == expected
                output["profiles"][arm] = row
                save()
                print("CONV_PACK_PROFILE_WINDOW", arm, flush=True)
            return True

        for engine in arms.values():
            row, _ = request(engine, name, ids, False)
            assert row["token_ids"] == expected
        for i in range(6):
            order = ("control", "packed") if i % 2 == 0 else ("packed", "control")
            pair = {}
            for arm in order:
                row, _ = request(arms[arm], name, ids, False)
                assert row["token_ids"] == expected
                row.update(metrics(row["timestamps_ns"]))
                pair[arm] = row
            output["pairs"].append(pair)
            print("CONV_PACK_MODEL_PAIR", name, i + 1, [pair[arm]["tpot_ms"] for arm in order], flush=True)
            save()
        drops = [100 * (1 - row["packed"]["tpot_ms"] / row["control"]["tpot_ms"]) for row in output["pairs"]]
        output.update(paired_drops_pct=drops, paired_drop_pct=median(drops), wins=sum(d > 0 for d in drops),
                      median_tpot_ms={arm: median(row[arm]["tpot_ms"] for row in output["pairs"])
                                      for arm in arms})
        save()
        return True
    finally:
        if sys.exc_info()[0] is None:
            for engine in arms.values():
                engine.model_runner.clear_decode_graph_cache()


@torch.inference_mode()
def run(args):
    probe = json.loads(args.probe.read_text())
    assert probe["exact"] and probe["wins"] >= 8 and probe["paired_drop_pct"] > 0
    base = json.loads(args.baseline.read_text())
    assert base["complete"] and base["gdn_ab_stream"]
    assert base["model_sha256"] == MODEL_SHA and base["config_sha256"] == CONFIG_SHA
    assert base["timed_output_boundary"] == [33, 240]
    assert torch.cuda.get_device_capability() == (12, 0)
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    model, config, loaded = prepare_model(args.model, weights)
    assert loaded == base["loaded"]
    report = dict(complete=False, profile=args.profile, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  loaded=loaded, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  timed_output_boundary=[33, 240], cases={})

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        tmp.replace(args.output)

    passed = True
    cases = ("repeat128",) if args.profile else ("repeat128", "wiki2048")
    for name in cases:
        result = dict(input_ids=base["prompts"][name])
        report["cases"][name] = result
        passed = run_case(model, config, base, name, result, save, profile=args.profile) and passed
    assert all(layer.reference_calls == 0 for layer in model.modules() if isinstance(layer, Int4Linear))
    report.update(complete=True, numeric_gate=passed, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    save()
    print("CONV_PACK_MODEL_COMPLETE", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "baseline", "probe", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".tmp").exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(4)
    run(args)
