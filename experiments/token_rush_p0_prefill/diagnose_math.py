"""Replay the archived Math continuation and inspect its full-logit outliers."""

import argparse
from json import loads
from math import ceil
from pathlib import Path

import torch

from acceptance import (
    CHUNK, GatedDeltaNet, PagedAttention, assemble_hybrid_engine, prepare_model,
    request, save, sha256, verified_inputs,
)


@torch.inference_mode()
def run(args):
    baseline = loads(args.report.read_text())
    case, = [c for c in baseline["cases"] if c["corpus"] == "math" and len(c["input_ids"]) == 256]
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model, cfg, _ = prepare_model(args.model, weights)
    for m in model.modules():
        if isinstance(m, GatedDeltaNet):
            m.prepare_fused_decode_conv_pack()
        elif isinstance(m, PagedAttention):
            m.prepare_fused_decode_qkv(ordered_stats=True)
    model.prepare_fused_decode_residual_norm()
    blocks = ceil((len(case["input_ids"]) + len(case["teacher_ids"]) - 1) / 16)
    engine = assemble_hybrid_engine(model, cfg, block_size=16, num_blocks=blocks, max_num_batched_tokens=CHUNK)
    _, a = request(model, engine, case, "off", False, teacher=True)
    _, b = request(model, engine, case, baseline["policy"], False, teacher=True)
    rows = []
    for step, (x, y) in enumerate(zip(a, b, strict=True), 1):
        x, y = x.double(), y.double()
        d = y - x
        centered_d = d - d.mean()
        centered_x = x - x.mean()
        rows.append(dict(step=step, relative_l2=float(d.norm()/x.norm()),
                         centered_relative_l2=float(centered_d.norm()/centered_x.norm()),
                         offset=float(d.mean()), max_abs=float(d.abs().max()),
                         reference_top1_probability=float(x.softmax(0).max()),
                         candidate_top1_probability=float(y.softmax(0).max()),
                         reference_top5=x.topk(5).indices.tolist(), candidate_top5=y.topk(5).indices.tolist()))
    save(args.output, dict(model_sha256=baseline["model_sha256"], compared_report_sha256=sha256(args.report),
                           policy=baseline["policy"], input_ids=case["input_ids"], teacher_ids=case["teacher_ids"],
                           steps=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    run(args)
