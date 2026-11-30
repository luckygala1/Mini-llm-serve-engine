"""Evaluate two group-aligned Split-K tiles without loading the whole model."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys

import torch
import triton
import triton.language as tl
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmark/external_engines"), str(ROOT / "results/shared_w4/20261129_decode_same_batch")]

from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.ops.residual_norm import residual_norm
from shared_w4 import gemm_kind
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


WIDTH = 5120
LAYER_COUNT = 8
EPSILON = 1e-6


@triton.jit
def split_projection(Q, S, X, P, K: tl.constexpr, TILE: tl.constexpr, LAYOUT: tl.constexpr):
    row, split = tl.program_id(0), tl.program_id(1)
    cols = split * TILE + tl.arange(0, TILE)
    byte = cols // 2
    if LAYOUT == "paired_down":
        byte = (byte // 512) * 512 + ((byte % 256) // 2) * 4 + ((byte % 512) // 256) * 2 + byte % 2
    elif LAYOUT == "gdn_lane":
        byte = (byte // 64) * 64 + (byte % 32) * 2 + (byte // 32) % 2
    else:
        tl.static_assert(LAYOUT == "row_major")
    valid = cols < K
    packed = tl.load(Q + row * (K // 2) + byte, valid, other=0).to(tl.uint32)
    scale = tl.load(S + row * (K // 128) + cols // 128, valid, other=0).to(tl.float32)
    x = tl.load(X + cols, valid, other=0).to(tl.float32)
    values = ((packed >> ((cols % 2) * 4)) & 15).to(tl.float32) - 8.0
    part = tl.sum((values * scale) * x, 0)
    tl.store(P + split * 5120 + row, part)


@triton.jit
def finish(P, X, W, R, Y, EPS: tl.constexpr, WIDTH: tl.constexpr, PARTS: tl.constexpr):
    i = tl.arange(0, 8192)
    acc = tl.full((8192,), 0.0, tl.float32)
    for split in tl.static_range(PARTS):
        acc += tl.load(P + split * WIDTH + i, i < WIDTH, other=0)
    projection = acc.to(tl.bfloat16).to(tl.float32)
    x = tl.load(X + i, i < WIDTH, other=0).to(tl.float32)
    w = tl.load(W + i, i < WIDTH, other=0).to(tl.float32)
    residual = (x + projection).to(tl.bfloat16)
    tl.store(R + i, residual, i < WIDTH)
    z = residual.to(tl.float32)
    inverse = tl.rsqrt(tl.sum(z * z, 0) / WIDTH + EPS)
    tl.store(Y + i, (z * inverse) * (1.0 + w), i < WIDTH)


def load(tensors, layer, role, layout):
    stem = f"model.layers.{layer}.{role}"
    n, k = tensors.get_tensor(stem + ".weight_shape").tolist()
    assert n == WIDTH and k in (6144, 17408)
    q = tensors.get_tensor(stem + ".weight_packed").contiguous().view(torch.uint8).cuda()
    scale = tensors.get_tensor(stem + ".weight_scale").cuda()
    exact_min = -8 * scale.float()
    minimum = exact_min.bfloat16()
    assert torch.equal(minimum.float(), exact_min)
    paired = layout == "paired_down"
    module = Int4Linear(q, scale, minimum, (n, k), 128, backend="cuda",
        gemm_backend=gemm_kind("ordered_prefill_gdn_ab", stem.removeprefix("model."), (n, k), 128),
        gemv_backend="decoder_mlp_head_vec4", symmetric_vec4=paired,
        paired_down=paired, gdn_lane_layout="gdn_lane" if layout=="gdn_lane" else None)
    norm = tensors.get_tensor(f"model.layers.{layer}.post_attention_layernorm.weight").cuda()
    assert norm.shape == (WIDTH,) and norm.dtype == torch.bfloat16
    return module, norm, stem


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def sample_errors(a, b):
    assert a.dtype == b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    af, bf = a.float(), b.float()
    d = af - bf
    return dict(bitwise_mismatches=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                max_abs=float(d.abs().max()), relative_l2=float(d.norm()/af.norm()))


def time_pairs(control, candidate, layer_count):
    pairs = []
    for i in range(6):
        pair = {}
        arms = (("control", control), ("candidate", candidate))
        for label, graph in arms if i % 2 == 0 else arms[::-1]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(64):
                graph.replay()
            end.record()
            end.synchronize()
            pair[label] = start.elapsed_time(end)*1000/(64*layer_count)
        pairs.append(pair)
    return pairs


def measure(cases, layout, tile, rng):
    k = cases[0][0].in_features
    parts = triton.cdiv(k, tile)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    inputs = [(torch.randn((1,k), **options)*0.125, torch.randn((1,WIDTH), **options)*0.125)
              for _ in cases]

    def run(candidate):
        outputs = []
        for (m, norm, _), (x, x_residual) in zip(cases, inputs, strict=True):
            if candidate:
                partials = torch.empty((parts, WIDTH), dtype=torch.float32, device=x.device)
                r, y = torch.empty_like(x_residual), torch.empty_like(x_residual)
                split_projection[(WIDTH, parts)](m.qweight, m.scale, x, partials, k, tile, layout,
                                                  num_warps=4, enable_fp_fusion=False)
                finish[(1,)](partials, x_residual, norm, r, y, EPSILON, WIDTH, parts,
                             num_warps=8, enable_fp_fusion=False)
                outputs.append((r, y, partials))
            else:
                y = m(x, raw_gemv=True)
                r, z = residual_norm(x_residual, y, norm, EPSILON)
                outputs.append((r, z, y))
        return outputs

    control, candidate = [capture(partial(run, mode)) for mode in (False, True)]
    control[0].replay()
    candidate[0].replay()
    precision = []
    for (ra, ya, pa), (rb, yb, pb) in zip(control[1], candidate[1], strict=True):
        ref, trial = pa.flatten(), pb.sum(dim=0)
        precision.append(dict(projection=sample_errors(ref.bfloat16(), trial.bfloat16()),
                              residual=sample_errors(ra, rb), normalized=sample_errors(ya, yb),
                              partial_fp32_max_abs=float((ref-trial).abs().max())))
    pairs = time_pairs(control[0], candidate[0], len(cases))

    def epilogue(fused):
        results = []
        arm = candidate if fused else control
        for (_, norm, _), (_, x), (_, _, p) in zip(cases, inputs, arm[1], strict=True):
            if fused:
                r, y = torch.empty_like(x), torch.empty_like(x)
                finish[(1,)](p, x, norm, r, y, EPSILON, WIDTH, parts, num_warps=8, enable_fp_fusion=False)
            else:
                r, y = residual_norm(x, p, norm, EPSILON)
            results.append((r, y))
        return results

    epilogue_arms = [capture(partial(epilogue, fused)) for fused in (False, True)]
    epilogue_pairs = time_pairs(*(arm[0] for arm in epilogue_arms), len(cases))
    improvement = [1 - p["candidate"]/p["control"] for p in pairs]
    return dict(tile_k=tile, split_parts=parts, partial_size_bytes=parts * WIDTH * 4,
                added_write_read_bytes=(parts-1) * WIDTH * 8, grid_ctas=parts * WIDTH,
                pairs_us=pairs, epilogue_pairs_us=epilogue_pairs, paired_drop=median(improvement), wins=sum(x>0 for x in improvement),
                precision=precision)


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_capability() == (12,0)
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    cfg = Qwen35Config.from_path(args.model)
    cases = (
        ("mlp_down", "mlp.down_proj", "paired_down", range(LAYER_COUNT), (8192,4096)),
        ("attention_out", "self_attn.o_proj", "row_major", cfg.attention_layers[:LAYER_COUNT], (4096,2048)),
        ("gdn_out", "linear_attn.out_proj", "gdn_lane", cfg.gdn_layers[:LAYER_COUNT], (4096,2048)),
    )
    rng = torch.Generator(device="cuda").manual_seed(20261130)
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, cases={})
    with safe_open(str(weights), framework="pt", device="cpu") as tensors:
        for name, role, layout, layers, tiles in cases:
            modules = [load(tensors, idx, role, layout) for idx in layers]
            assert len(modules) == LAYER_COUNT
            m0 = modules[0][0]
            report["cases"][name] = dict(layout=layout, shape=[WIDTH,m0.in_features], baseline=m0.decode_gemv_kind(),
                                         keys=[entry[2] for entry in modules],
                                         trials=[measure(modules, layout, size, rng) for size in tiles])
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            del modules
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt-artifact", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(4)
    run(args)
