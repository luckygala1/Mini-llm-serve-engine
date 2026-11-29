"""Trace K8's first real 27B differences and verify candidate tile recurrences."""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path

import torch

from attention_teacher import collect
from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.engine.sequence import Sequence
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from model_acceptance import assemble, build, check_request
from raw_decode import NEW_TOKENS, save
from stage_probe import errors
from tail_epilogue import (MODES, PREFERRED, TailAttention, isolate_value_tiles,
                           native_qk_comparison)
from workload import CONFIG_SHA, MODEL_SHA, sha256

PROMPT = "wiki2048"
PROBES = (*range(127, 138), 145, 163, 174, 175, 200, 239, 255)
REFERENCE = "post_norm"


def samples(report, attention, model, config, ids, expected):
    engine = assemble(model, config, ids)
    assert 2048 == len(ids) and len(expected) == NEW_TOKENS
    runner = engine.model_runner
    before = runner.decode_graph_stats.copy()
    seq = Sequence(0, PROMPT, ids.copy(), max_new_tokens=NEW_TOKENS)
    attention.record = True
    output_path = report["output_path"]
    engine.add_request(seq)
    sampling = SamplingParams(temperature=0)
    try:
        while not seq.is_finished:
            engine.step(sampling)
            step = len(seq.output_token_ids)
            if step not in PROBES:
                continue
            assert len(attention.layers) == 16
            for layer, (q, k, v, meta, cache, captured) in sorted(attention.layers.items()):
                adjusted = replace(meta, seq_lens=meta.seq_lens - 1)
                length = int(adjusted.seq_lens[0])
                assert length == len(ids) + step - 1
                keys, values = cache.get_layer_cache(layer)
                for pool, new in ((keys, k), (values, v)):
                    assert torch.equal(pool.flatten(0, 1).index_select(0, meta.slot_mapping), new)
                baseline = FusedGatherAttention._split_value_sdpa(
                    q, keys, values, adjusted, adjusted.block_table.shape[1] * 16,
                )
                assert torch.equal(baseline.view(torch.int16), captured.view(torch.int16))
                variants, scores = attention.evaluate(q, keys, values, adjusted, MODES)
                old = attention.ops(q.contiguous(), (keys, values), adjusted, merge=(False, False, True))
                assert torch.equal(old.view(torch.int16), variants[REFERENCE].view(torch.int16))
                outputs = {name: errors(baseline, out) for name, out in variants.items()}
                row = dict(output_index=step, length=length, layer=layer, variants=outputs)
                if outputs[REFERENCE]["different"] and len(report["qk_checks"]) < 6:
                    qk = native_qk_comparison(q, keys, scores, adjusted, length)
                    report["qk_checks"].append(dict(output_index=step, layer=layer, **qk))
                    if report["tile_isolation"] is None:
                        report["tile_isolation"] = dict(
                            output_index=step, layer=layer,
                            rows=isolate_value_tiles(attention, q, keys, values, adjusted, length),
                        )
                report["snapshots"].append(row)
            counts = {name: sum(row["variants"][name]["different"] for row in report["snapshots"] if row["output_index"] == step)
                      for name in MODES}
            print("REAL_TAIL_SLICE", step, counts, flush=True)
            save(output_path, {k: v for k, v in report.items() if k != "output_path"})
        assert seq.output_token_ids == expected
        report["reference_graph"] = check_request(model, engine, seq, before, NEW_TOKENS, ids)
    finally:
        attention.record = False
        attention.layers.clear()
        runner.clear_decode_graph_cache()


def replay_teacher(report, model, config, attention, ids, teacher, first_known_difference):
    selectors = (
        ("prior_post_norm", REFERENCE, None),
        ("candidate_only_before_first", REFERENCE, "before"),
        ("candidate_only_at_first", REFERENCE, "at"),
    )
    eligible = [name for name in PREFERRED if all(row["variants"][name]["different"] == 0
                                                 for row in report["snapshots"])]
    proposed = eligible[0] if eligible else None
    report["all_snapshot_exact_modes"] = eligible
    report["full_candidate"] = proposed
    if proposed and proposed != REFERENCE:
        selectors = (*selectors, ("candidate_exact_snapshots", proposed, None))
    target_length = len(ids) + first_known_difference - 1
    attention.target_length = target_length
    blocks = ceil((len(ids) + NEW_TOKENS - 1) / 16)
    reference, ref_argmax, graph = collect(
        model, config, attention, PROMPT, ids, teacher, split=False, blocks=blocks,
    )
    assert ref_argmax == teacher[1:]
    report["teacher_reference_graph"] = graph
    for name, mode, mask in selectors:
        attention.mode, attention.mask = mode, mask
        # The single-step clamps isolate history and first differing position.
        count = len(teacher) if mask is None else first_known_difference + 1
        candidate, actual, stats = collect(
            model, config, attention, PROMPT, ids, teacher[:count], split=True, blocks=blocks,
        )
        rows = [
            dict(output_index=index, reference_argmax=old_id, candidate_argmax=new_id,
                 **errors(old, new))
            for index, (old, new, old_id, new_id) in enumerate(
                zip(reference[:count - 1], candidate, ref_argmax[:count - 1], actual, strict=True), 2,
            )
        ]
        first_value = next((row["output_index"] for row in rows if row["different"]), None)
        first_argmax = next((row["output_index"] for row in rows if row["reference_argmax"] != row["candidate_argmax"]), None)
        report["teacher"][name] = dict(mode=mode, gpu_mask=mask, graph=stats, rows=rows,
                                        first_value_difference=first_value, first_argmax_difference=first_argmax)
        print("TAIL_TEACHER", name, first_value, first_argmax, flush=True)
        save(report["output_path"], {k: v for k, v in report.items() if k != "output_path"})
    assert not any(m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    baseline, prior = [json.loads(p.read_text()) for p in (args.baseline, args.prior)]
    assert baseline["complete"] and prior["complete"]
    assert baseline["loaded"] == prior["loaded"] and baseline["timed_output_boundary"] == [33, 240]
    for doc in (baseline, prior):
        assert doc["model_sha256"] == MODEL_SHA and doc["config_sha256"] == CONFIG_SHA
    ids = baseline["prompts"][PROMPT]
    expected = baseline["cases"][PROMPT]["trials"][0]["token_ids"]
    case = prior["cases"][PROMPT]
    assert case["prompt_ids"] == ids and case["reference"]["ids"] == expected
    first_known_difference = next(row["output_index"] for row in case["teacher"]["steps"] if row["different"])
    library_hash = sha256(args.library)
    assert library_hash == prior["candidate_binary_sha256"]
    weights = args.model / "model.safetensors"
    assert sha256(weights) == MODEL_SHA and sha256(args.model / "config.json") == CONFIG_SHA
    attention = TailAttention(args.library)
    model, config, loaded = build(args.model, weights, attention)
    assert loaded == baseline["loaded"]
    report = dict(
        complete=False, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), candidate_binary_sha256=library_hash,
        model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, baseline_sha256=sha256(args.baseline),
        prior_sha256=sha256(args.prior), output_path=args.output, prompt_ids=ids, teacher_ids=expected,
        first_prior_model_difference=first_known_difference, snapshots=[], qk_checks=[], tile_isolation=None, teacher={},
    )
    samples(report, attention, model, config, ids, expected)
    assert len(report["snapshots"]) == len(PROBES) * 16
    replay_teacher(report, model, config, attention, ids, expected, first_known_difference)
    del report["output_path"]
    report["complete"] = True
    save(args.output, report)
    print("ATTENTION_TAIL_DIAGNOSIS_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "library", "baseline", "prior", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    run(args)
