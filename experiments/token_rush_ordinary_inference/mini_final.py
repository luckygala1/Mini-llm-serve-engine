"""Benchmark the frozen explicit Decode switches and export same-input Mini trials."""

import argparse
import json
from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "token_rush_p1_paged_kv"))
from acceptance import (
    CONFIG_SHA, FIRST, LAST, MODEL_SHA, NEW_TOKENS, GatedDeltaNet, Int4Linear, PagedAttention,
    prepare_model, run_case, save, sha256, verified_inputs,
)


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_capability() == (12, 0)
    history = json.loads(args.baseline.read_text())
    weights, short = verified_inputs(args.model, args.prompt_artifact)
    assert history["model_sha256"] == MODEL_SHA and history["config_sha256"] == CONFIG_SHA
    assert history["prompts"]["repeat128"] == short and history["timed_output_boundary"] == [FIRST, LAST]
    model, config, loaded = prepare_model(args.model, weights)
    assert loaded == history["loaded"]
    model.prepare_fused_decode_residual_norm()
    attention, gdn = [], []
    recurrent = None
    if args.inplace_gdn_state:
        from mini_llm.ops.gdn_inplace_state import load_inplace_recurrent
        recurrent = load_inplace_recurrent()

    for layer in model.modules():
        if isinstance(layer, GatedDeltaNet):
            layer.prepare_fused_decode_conv_pack()
            gdn.append(layer)
        elif isinstance(layer, PagedAttention):
            layer.prepare_fused_decode_qkv(ordered_stats=True, write_paged_kv=True)
            if args.paged_output_gate and not hasattr(layer, "fuse_paged_k8_gate"):
                raise ValueError("The fused Paged K8 gate is absent from this checkout")
            attention.append(layer)
    assert len(gdn) == 48 and len(attention) == 16

    def switch(_, active):
        for layer in attention:
            layer.fuse_decode_kv_write = active
            if args.paged_output_gate:
                layer.fuse_paged_k8_gate = active
        if recurrent is not None:
            for layer in gdn:
                layer.decode_recurrent_inplace = recurrent if active else None

    captured_prompts = history["prompts"]
    report = dict(complete=False, engine="mini", profile=False, cases={}, prompts=captured_prompts,
                  model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, baseline_sha256=sha256(args.baseline),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), kv_dtype="bfloat16",
                  timed_output_boundary=[FIRST,LAST], output_tokens=NEW_TOKENS, loaded=loaded,
                  corpus_sha256=history["corpus_sha256"], selected=dict(
                      direct_paged_kv_write=True, paged_output_gate=args.paged_output_gate,
                      inplace_gdn_state=args.inplace_gdn_state, tensor_core_prefill="off"))
    diagnostic_path = args.output / "mini-pairs.json"
    for context, ids in captured_prompts.items():
        expected = history["cases"][context]["trials"][0]["token_ids"]
        row = dict(input_ids=ids)
        report["cases"][context] = row
        run_case(model, config, (model,), context, ids, expected, row, lambda: save(diagnostic_path, report),
                 False, switch=switch)
        assert row["numeric_gate"] and len(row["pairs"]) == 6
        save(diagnostic_path, report)
    assert all(m.reference_calls == 0 for m in model.modules() if isinstance(m, Int4Linear))
    report.update(complete=True, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save(diagnostic_path, report)
    export_cases = {name: {"trials": [p["candidate"] for p in row["pairs"][:3]]}
                    for name, row in report["cases"].items()}
    save(args.output / "mini.json", dict(report, cases=export_cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--paged-output-gate", action="store_true")
    parser.add_argument("--inplace-gdn-state", action="store_true")
    args = parser.parse_args()
    if any((args.output / file).exists() for file in ("mini.json", "mini-pairs.json")):
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    run(args)
