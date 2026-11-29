"""Validate the 384-capacity Decode-only K8 route on the pinned 27B model."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from mini_llm.models.qwen3_5.model import PagedAttention
from mini_llm.ops import _paged_attention_k8
from mini_llm.ops.int4_linear import Int4Linear
from stream_ab import compare_rows, make_engine, metrics, prepare_model, profile_request, request
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


@torch.inference_mode()
def run(args):
    probe = json.loads(args.probe.read_text())
    assert probe["complete"] and probe["cases"]["384"]["numeric_gate"]
    assert probe["binary_sha256"] == sha256(Path(_paged_attention_k8.__file__))
    baseline = json.loads(args.baseline.read_text())
    assert baseline["complete"] and baseline["gdn_ab_stream"]
    assert baseline["model_sha256"] == MODEL_SHA and baseline["config_sha256"] == CONFIG_SHA
    assert baseline["timed_output_boundary"] == [33, 240]
    assert torch.cuda.get_device_capability() == (12, 0)

    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    model, config, loaded = prepare_model(args.model, weights)
    assert loaded == baseline["loaded"]
    layers = [layer for layer in model.modules() if isinstance(layer, PagedAttention)]
    attention = layers[0].backend
    assert len(layers) == 16 and all(layer.backend is attention for layer in layers)
    assert attention.varlen_kv and attention.paged_k8 is not None

    case = "repeat128"
    ids = baseline["prompts"][case]
    expected = baseline["cases"][case]["trials"][0]["token_ids"]
    assert len(ids) == 128 and len(expected) == 256
    control = make_engine(model, config, len(ids), ab_stream=True)
    candidate = make_engine(model, config, len(ids), ab_stream=True)
    arms = {"baseline": control, "candidate": candidate}
    original = attention._varlen_sdpa
    calls = {"warmup": 0, "capture": 0}
    report = dict(complete=False, numeric_gate=False, model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, binary_sha256=probe["binary_sha256"], loaded=loaded,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  gdn_ab_stream=True, input_ids=ids, bucket=384, timed_output_boundary=[33, 240], pairs=[])

    def short_k8(q, keys, values, metadata, tokens):
        assert tokens == 384
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "warmup"
        calls[phase] += 1
        return attention.paged_k8(q, keys, values, metadata)

    def save():
        scratch = args.output.with_suffix(".tmp")
        scratch.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        scratch.replace(args.output)

    try:
        base, base_logits = request(control, case, ids, True, diagnostic=True)
        attention._varlen_sdpa = short_k8
        try:
            new, new_logits = request(candidate, case, ids, True, diagnostic=True)
        finally:
            del attention._varlen_sdpa
        assert attention._varlen_sdpa is original
        assert calls == {"warmup": 32, "capture": 16}
        assert base["token_ids"] == expected
        errors = compare_rows(base_logits, new_logits)
        del base_logits, new_logits
        assert len(errors) == 255
        exact = sum(row["mismatches"] == 0 for row in errors)
        report.update(baseline=base, candidate=new, dispatch_counts=calls, logits=errors,
                      bitwise_logits=exact, numeric_gate=exact == 255 and new["token_ids"] == expected)
        print("SHORT_K8_MODEL_DIAGNOSTIC", exact, report["numeric_gate"], flush=True)
        save()
        if report["numeric_gate"] and args.profile:
            report["profile"] = {}
            for arm, engine in arms.items():
                trial = profile_request(engine, ids)
                assert trial["token_ids"] == expected
                report["profile"][arm] = trial
                print("SHORT_K8_PROFILE_CAPTURE", arm, flush=True)
                save()
        elif report["numeric_gate"]:
            for engine in arms.values():
                warm, _ = request(engine, case, ids, False)
                assert warm["token_ids"] == expected
            for index in range(6):
                order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                pair = {}
                for arm in order:
                    trial, _ = request(arms[arm], case, ids, False)
                    assert trial["token_ids"] == expected
                    trial.update(metrics(trial["timestamps_ns"]))
                    pair[arm] = trial
                report["pairs"].append(pair)
                print("SHORT_K8_MODEL_PAIR", index + 1, [pair[arm]["tpot_ms"] for arm in order], flush=True)
                save()
            drops = [100 * (1 - pair["candidate"]["tpot_ms"] / pair["baseline"]["tpot_ms"])
                     for pair in report["pairs"]]
            report.update(paired_drops_pct=drops, paired_drop_pct=median(drops),
                          wins=sum(drop > 0 for drop in drops),
                          median_tpot_ms={arm: median(pair[arm]["tpot_ms"] for pair in report["pairs"])
                                          for arm in arms})
        assert all(module.reference_calls == 0 for module in model.modules() if isinstance(module, Int4Linear))
        report.update(complete=True, peak_cuda_bytes=torch.cuda.max_memory_allocated())
        save()
        print("SHORT_K8_MODEL_COMPLETE", flush=True)
    finally:
        for engine in arms.values():
            engine.model_runner.clear_decode_graph_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "probe", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".tmp").exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(4)
    run(args)
