"""Bounded GEMV A/B with synthetic inputs at the model's two MLP shapes.

CUDA Graph timing amortizes repeated GEMVs; it is not full-model TPOT or an
Nsight kernel-duration measurement. Rotating independent copies increases the
weight working set, but does not reproduce the model's complete memory traffic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CASES = {"gate_up": (17408, 5120), "down": (5120, 17408)}
EXTENSIONS = {"baseline": "gemv", "warp_reduce": "gemv_warp_reduce"}
SOURCES = ("csrc/adasprint/int4_gemv.cu", "csrc/optimized/int4_gemv_warp_reduce.cu",
           "setup_int4.py", "src/mini_llm/ops/int4_linear.py",
           "benchmark/benchmark_int4_gemv.py")


def provenance():
    result = {"source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in SOURCES}}
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        result["git_status"] = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        result["git_unavailable"] = str(exc)
    return result


def make_inputs(torch, case, seed, count):
    n, k = CASES[case]
    gen = torch.Generator(device="cuda").manual_seed(seed + list(CASES).index(case))
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=gen)
    scale = (torch.rand((n, k // 128), device="cuda", generator=gen) * 0.02 + 0.005).bfloat16()
    minimum = (-7.5 * scale.float()).bfloat16()
    x = torch.randn(k, device="cuda", generator=gen).bfloat16()
    # Copies have identical contents but distinct device addresses. Both backends
    # consume these same buffers, avoiding a larger working set for just one side.
    copies = [(q, scale, minimum, x, 128)]
    copies.extend((q.clone(), scale.clone(), minimum.clone(), x, 128)
                  for _ in range(count - 1))
    return copies


def error_metrics(torch, actual, expected):
    actual, expected = actual.double(), expected.double()
    delta = actual - expected
    return {"max_abs_error": delta.abs().max().item(),
            "relative_l2_error": (delta.norm() / expected.norm().clamp_min(1e-30)).item()}


def check_outputs(torch, functions, inputs):
    q, scale, minimum, x, group = inputs
    n, k = q.shape[0], x.numel()
    # Only eight rows are unpacked on the CPU, never the entire matrix/model.
    rows = torch.linspace(0, n - 1, min(8, n), dtype=torch.long)
    gpu_rows = rows.to(q.device)
    packed = q.index_select(0, gpu_rows).cpu()
    codes = torch.empty((len(rows), k), dtype=torch.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    s = scale.index_select(0, gpu_rows).cpu().double().repeat_interleave(group, dim=1)
    m = minimum.index_select(0, gpu_rows).cpu().double().repeat_interleave(group, dim=1)
    reference = ((codes.double() * s + m) * x.cpu().double()).sum(dim=1)
    outputs, checks = {}, {"reference_rows": rows.tolist(), "rtol": 2e-4, "atol": 2e-4}
    for name, fn in functions.items():
        value = fn(*inputs)
        if value.dtype != torch.float32 or value.shape != (n,):
            raise RuntimeError(f"{name}: wrong GEMV output contract")
        if not torch.isfinite(value).all().item():
            raise RuntimeError(f"{name}: nonfinite output")
        selected = value.index_select(0, gpu_rows).cpu().double()
        torch.testing.assert_close(selected, reference, rtol=checks["rtol"], atol=checks["atol"])
        checks[name] = error_metrics(torch, selected, reference)
        outputs[name] = value
    if len(outputs) == 2:
        a, b = outputs["baseline"], outputs["warp_reduce"]
        torch.testing.assert_close(b, a, rtol=checks["rtol"], atol=checks["atol"])
        checks["candidate_vs_baseline_all_rows"] = error_metrics(torch, b, a)
    checks["passed"] = True
    return checks


def capture(torch, fn, copies, args):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(args.warmup):
            fn(*copies[i % len(copies)])
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(args.graph_calls):
            output = fn(*copies[i % len(copies)])
    # Keep graph outputs alive. Captured addresses and input allocations persist
    # for the entire paired comparison; separate graphs use separate pools.
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph, output


def measure(torch, graph, args):
    # Rewarm the same rotation before every trial; exclude it from measurement.
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (args.replays * args.graph_calls)


def run_case(torch, case, functions, args):
    copies = make_inputs(torch, case, args.seed, args.weight_copies)
    bytes_per_copy = sum(t.numel() * t.element_size() for t in copies[0][:3])
    result = {"case": case, "N": CASES[case][0], "K": CASES[case][1], "group_size": 128,
              "input_kind": "synthetic_shape_matched", "seed": args.seed + list(CASES).index(case),
              "weight_copies": args.weight_copies, "logical_weight_bytes_per_copy": bytes_per_copy,
              "logical_weight_working_set_bytes": bytes_per_copy * args.weight_copies}
    if args.mode == "profile":
        name, fn = next(iter(functions.items()))
        for i in range(args.warmup):
            fn(*copies[i % len(copies)])
        torch.cuda.synchronize()
        output = fn(*copies[0])
        torch.cuda.synchronize()
        result.update(backend=name, profile_target_copy=0, warmup_calls=args.warmup,
                      target_calls=1, timing_kind="profile_not_benchmark")
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Nonfinite profile output")
        return result

    result["correctness"] = check_outputs(torch, functions, copies[0])
    graphs = {name: capture(torch, fn, copies, args) for name, fn in functions.items()}
    trials, ratios = [], []
    names = list(functions)
    for pair in range(args.pairs):
        order = names if pair % 2 == 0 else names[::-1]
        values = {}
        for order_index, name in enumerate(order):
            values[name] = measure(torch, graphs[name][0], args)
            trials.append({"pair": pair, "order_index": order_index, "backend": name,
                           "us_per_gemv": values[name]})
        if len(values) == 2:
            ratios.append(values["baseline"] / values["warp_reduce"])
    result.update(graph_calls=args.graph_calls, replays_per_trial=args.replays, trials=trials,
                  summary={name: {"median_us": statistics.median(
                      row["us_per_gemv"] for row in trials if row["backend"] == name)} for name in names})
    if ratios:
        result.update(paired_baseline_over_candidate_ratios=ratios,
                      median_paired_ratio=statistics.median(ratios))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, "all"], default="all")
    parser.add_argument("--backend", choices=[*EXTENSIONS, "both"], default="both")
    parser.add_argument("--mode", choices=["benchmark", "profile"], default="benchmark")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--graph-calls", type=int, default=32)
    parser.add_argument("--weight-copies", type=int, default=4)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if min(args.graph_calls, args.weight_copies, args.replays, args.pairs) <= 0 or args.warmup < 0:
        parser.error("Counts must be positive; warmup may be zero for a profiler-only launch")
    if args.graph_calls % args.weight_copies:
        parser.error("graph-calls must be an integer multiple of weight-copies")
    if args.mode == "profile" and (args.case == "all" or args.backend == "both"):
        parser.error("profile mode requires exactly one --case and one --backend")
    if args.output.exists():
        parser.error("Output exists; choose a new report path to preserve previous results")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "mode": args.mode, "created_utc": datetime.now(timezone.utc).isoformat(),
              "arguments": {key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items()}, "cases": [],
              "timing_scope": ("not measured; profile-only eager launch" if args.mode == "profile" else
                               "CUDA-event device span per Graph replay / GEMV calls; includes node/launch gaps"),
              "validation_scope": ("finite profile output only" if args.mode == "profile" else
                                   "all-row A/B comparison and eight CPU FP64 reference rows outside timing"),
              "excluded": ["input allocation", "correctness checks", "capture", "warmup", "D2H results"],
              "limitations": ["synthetic inputs, not checkpoint tensors",
                              "weight copies rotate by address; no explicit cache flush",
                              "one weight copy is a hot-reuse control; multiple copies are not full-model traffic",
                              "no measured DRAM bandwidth, TPOT, or end-to-end speedup claim",
                              "profile-mode timings must not be used as formal benchmark results"]}
    try:
        report.update(provenance())
        # Run before CUDA initialization; never interrupt another person's job.
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        if processes.strip():
            raise RuntimeError("GPU compute process present; stop here without competing or killing jobs")
        import torch
        from mini_llm.ops.int4_linear import extension
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA runtime unavailable; no GPU result was produced")
        report.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(), compute_capability=list(torch.cuda.get_device_capability()))
        names = list(EXTENSIONS) if args.backend == "both" else [args.backend]
        functions = {name: extension(EXTENSIONS[name]) for name in names}
        # Record the artifact actually imported, not just the source intended
        # for this run. Build logs/source hashes must still accompany results.
        report["extension_artifacts"] = {}
        for name, fn in functions.items():
            path = Path(importlib.import_module(fn.__module__).__file__).resolve()
            report["extension_artifacts"][name] = {
                "module": fn.__module__, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        for case in CASES if args.case == "all" else [args.case]:
            result = run_case(torch, case, functions, args)
            report["cases"].append(result)
            print(json.dumps({key: result[key] for key in ("case", "summary", "median_paired_ratio")
                              if key in result}), flush=True)
        report["passed"] = True
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        traceback.print_exc()
    finally:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report: {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
