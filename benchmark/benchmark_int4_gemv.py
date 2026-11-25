"""Bounded GEMV comparisons with synthetic inputs at selected model projection shapes.

CUDA Graph timing amortizes repeated GEMVs; it is not full-model TPOT or an
Nsight kernel-duration measurement. Rotating independent copies increases the
weight working set, but does not reproduce the model's complete memory traffic.

The historical CUDA A/B and group128 A/B keep native FP32 output. Reference comparisons
include CUDA's FP32 -> BF16 cast inside the timed operation, matching the
pinned Token Rush Triton GEMV's BF16 output. No model backend is changed.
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
from reference_backends.tokenrush import DEFAULT_REFERENCE_SOURCE, TokenRushReference

CASES = {"gate_up": (17408, 5120), "down": (5120, 17408),
         "gdn_qkv": (10240, 5120), "gdn_z": (6144, 5120)}
# Keep historical --case all reports limited to the original MLP workloads.
CASE_GROUPS = {"all": ("gate_up", "down"), "gdn_inputs": ("gdn_qkv", "gdn_z")}
EXTENSIONS = {"baseline": "gemv", "warp_reduce": "gemv_warp_reduce",
              "group128_vec4": "gemv_group128_vec4",
              "group128_warp_row": "gemv_group128_warp_row",
              "group128": "gemv_group128"}
WARP_CONFIGS = {f"group128_w{w}": w for w in (4, 8, 16)}
EXTENSIONS.update({name: f"gemv_{name}" for name in WARP_CONFIGS})
REFERENCES = {"tokenrush_triton": 1, "tokenrush_splitk4": 4}
BACKEND_GROUPS = {
    "both": ("baseline", "warp_reduce"),
    "reference": ("warp_reduce", "tokenrush_triton"),
    "reference_splitk": ("warp_reduce", "tokenrush_splitk4"),
    "all": ("baseline", "warp_reduce", "tokenrush_triton"),
    "vec4_ab": ("group128_w4", "group128_vec4"),
    "warp_row_ab": ("group128_w4", "group128_warp_row"),
    "group128_sweep": ("warp_reduce", *WARP_CONFIGS),
    "group128_ab": ("warp_reduce", "group128"),
    "group128_reference": ("warp_reduce", "group128", "tokenrush_triton"),
}
SOURCES = ("csrc/adasprint/int4_gemv.cu", "csrc/optimized/int4_gemv_warp_reduce.cu",
           "csrc/optimized/int4_gemv_group128.cu",
           "setup_int4.py", "src/mini_llm/ops/int4_linear.py",
           "benchmark/benchmark_int4_gemv.py",
           "benchmark/reference_backends/tokenrush.py",
           "tools/prepare_tokenrush_reference.py")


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


def check_outputs(torch, functions, inputs, output_contract="fp32"):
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
    dtype = torch.float32 if output_contract == "fp32" else torch.bfloat16
    # One BF16 spacing (relative) plus the existing small absolute allowance
    # covers different FP32 reduction orders near BF16 rounding boundaries.
    # Record error against the unrounded FP64 result as well as this gate.
    rtol = 2e-4 if output_contract == "fp32" else 1 / 128
    target = reference if output_contract == "fp32" else reference.bfloat16().double()
    outputs, checks = {}, {"reference_rows": rows.tolist(), "rtol": rtol, "atol": 2e-4,
                          "output_contract": output_contract,
                          "reference": "eight CPU FP64 dot products; BF16-rounded for BF16 acceptance"}
    for name, fn in functions.items():
        value = fn(*inputs)
        if value.dtype != dtype or value.shape != (n,):
            raise RuntimeError(f"{name}: wrong GEMV output contract")
        if not torch.isfinite(value).all().item():
            raise RuntimeError(f"{name}: nonfinite output")
        selected = value.index_select(0, gpu_rows).cpu().double()
        torch.testing.assert_close(selected, target, rtol=checks["rtol"], atol=checks["atol"])
        checks[name] = error_metrics(torch, selected, reference)
        outputs[name] = value
    anchor = next(iter(outputs))
    checks["all_row_comparisons"] = {}
    for name, value in outputs.items():
        if name == anchor:
            continue
        torch.testing.assert_close(value, outputs[anchor], rtol=checks["rtol"], atol=checks["atol"])
        checks["all_row_comparisons"][f"{name}_vs_{anchor}"] = error_metrics(torch, value, outputs[anchor])
    if tuple(outputs) == BACKEND_GROUPS["both"]:
        checks["candidate_vs_baseline_all_rows"] = checks["all_row_comparisons"]["warp_reduce_vs_baseline"]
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


def run_case(torch, case, functions, args, references=None):
    copies = make_inputs(torch, case, args.seed, args.weight_copies)
    bytes_per_copy = sum(t.numel() * t.element_size() for t in copies[0][:3])
    result = {"case": case, "N": CASES[case][0], "K": CASES[case][1], "group_size": 128,
              "input_kind": "synthetic_shape_matched", "seed": args.seed + list(CASES).index(case),
              "weight_copies": args.weight_copies, "logical_weight_bytes_per_copy": bytes_per_copy,
              "logical_weight_working_set_bytes": bytes_per_copy * args.weight_copies,
              "output_contract": args.output_contract}
    # Compile and autotune each upstream shape eagerly, before any capture or
    # timed interval. The original upstream autotuner uses its own timing;
    # formal comparisons below always use the common rotating-weight harness.
    references = references or {}
    for reference in references.values():
        reference.prepare(copies[0])
    if references:
        result["reference_backends"] = {name: ref.metadata() for name, ref in references.items()}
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

    result["correctness"] = check_outputs(torch, functions, copies[0], args.output_contract)
    graphs = {name: capture(torch, fn, copies, args) for name, fn in functions.items()}
    trials = []
    names = list(functions)
    ratios = {name: [] for name in names[1:]}
    for pair in range(args.pairs):
        order = names if pair % 2 == 0 else names[::-1]
        if args.backend == "group128_sweep":
            offset = pair % len(names)
            order = names[offset:] + names[:offset]
        values = {}
        for order_index, name in enumerate(order):
            values[name] = measure(torch, graphs[name][0], args)
            trials.append({"pair": pair, "order_index": order_index, "backend": name,
                           "us_per_gemv": values[name]})
        for name in names[1:]:
            ratios[name].append(values[names[0]] / values[name])
    result.update(graph_calls=args.graph_calls, replays_per_trial=args.replays, trials=trials,
                  summary={name: {"median_us": statistics.median(
                      row["us_per_gemv"] for row in trials if row["backend"] == name)} for name in names})
    for summary in result["summary"].values():
        summary["logical_weight_GB_per_s"] = bytes_per_copy / (summary["median_us"] * 1000)
    result["paired_comparisons"] = {
        f"{names[0]}_over_{name}": {
            "numerator_backend": names[0], "denominator_backend": name,
            "ratios": values, "median_ratio": statistics.median(values),
            "median_denominator_latency_reduction_pct": statistics.median(
                (1 - 1 / value) * 100 for value in values),
        } for name, values in ratios.items()
    }
    # Preserve old consumers for the original baseline/warp_reduce comparison.
    if tuple(names) == BACKEND_GROUPS["both"]:
        result.update(paired_baseline_over_candidate_ratios=ratios["warp_reduce"],
                      median_paired_ratio=statistics.median(ratios["warp_reduce"]))
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, *CASE_GROUPS], default="all")
    parser.add_argument("--backend", choices=[*EXTENSIONS, *REFERENCES, *BACKEND_GROUPS], default="both")
    parser.add_argument("--output-contract", choices=["auto", "fp32", "bf16"], default="auto",
                        help="auto keeps CUDA-only FP32 and uses BF16 whenever a reference is selected")
    parser.add_argument("--tokenrush-source", type=Path, default=DEFAULT_REFERENCE_SOURCE,
                        help="Verified pinned quant.py, prepared explicitly before benchmarking")
    parser.add_argument("--mode", choices=["benchmark", "profile"], default="benchmark")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--graph-calls", type=int, default=None,
                        help="Default 32 for historical CUDA-only; 4 times weight-copies for group128 or reference comparisons")
    parser.add_argument("--weight-copies", type=int, default=None,
                        help="Default 4 for historical CUDA-only; 9 for group128 or reference comparisons (about 406 MiB)")
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args(argv)
    args.backend_names = list(BACKEND_GROUPS.get(args.backend, (args.backend,)))
    has_reference = any(name in REFERENCES for name in args.backend_names)
    # New group128 experiments use the same rotation as the pinned reference,
    # while old CUDA-only commands retain their historical measurement defaults.
    large_rotation = has_reference or any(name.startswith("group128") for name in args.backend_names)
    if args.output_contract == "auto":
        args.output_contract = "bf16" if has_reference else "fp32"
    if has_reference and args.output_contract != "bf16":
        parser.error("Token Rush returns BF16; reference comparisons require --output-contract bf16")
    if args.weight_copies is None:
        args.weight_copies = 9 if large_rotation else 4
    if args.graph_calls is None:
        args.graph_calls = 4 * args.weight_copies if large_rotation else 32
    if min(args.graph_calls, args.weight_copies, args.replays, args.pairs) <= 0 or args.warmup < 0:
        parser.error("Counts must be positive; warmup may be zero for a profiler-only launch")
    if args.graph_calls % args.weight_copies:
        parser.error("graph-calls must be an integer multiple of weight-copies")
    if args.mode == "profile" and (args.case in CASE_GROUPS or len(args.backend_names) != 1):
        parser.error("profile mode requires exactly one --case and one --backend")
    if args.mode == "profile" and has_reference:
        parser.error("Token Rush references support benchmark mode only; CUDA-only profile commands are unchanged")
    if args.output.exists():
        parser.error("Output exists; choose a new report path to preserve previous results")
    return args


def cuda_callable(torch, function, output_contract):
    """Include the required cast in the captured/timed callable, not after it."""
    if output_contract == "fp32":
        return function

    def run(*inputs):
        return function(*inputs).to(torch.bfloat16)

    return run


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 2, "passed": False, "mode": args.mode,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "arguments": {key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items()}, "cases": [],
              "timing_scope": ("not measured; profile-only eager launch" if args.mode == "profile" else
                               "CUDA-event device span / GEMV calls; includes required output cast/reduction and node/launch gaps"),
              "validation_scope": ("finite profile output only" if args.mode == "profile" else
                                   "all-row A/B comparison and eight CPU FP64 reference rows outside timing"),
              "output_contract": args.output_contract,
              "excluded": ["input allocation", "correctness checks", "Triton JIT/autotune",
                           "capture", "warmup", "D2H results"],
              "limitations": ["synthetic inputs, not checkpoint tensors",
                              "weight copies rotate by address; no explicit cache flush",
                              "one weight copy is a hot-reuse control; multiple copies are not full-model traffic",
                              "upstream autotune uses its original hot-input selection; no new full config sweep",
                              "standalone split-K includes its reduction, without Token Rush's fused Add+RMSNorm",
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
        functions, references = {}, {}
        # Record the artifact actually imported, not just the source intended
        # for this run. Build logs/source hashes must still accompany results.
        report["extension_artifacts"] = {}
        for name in args.backend_names:
            if name in REFERENCES:
                reference = TokenRushReference(args.tokenrush_source, split_k=REFERENCES[name])
                references[name] = reference
                functions[name] = reference
            else:
                fn = extension(EXTENSIONS[name])
                module = importlib.import_module(fn.__module__)
                implementation = getattr(module, "implementation", None)
                if name.startswith("group128") and implementation != "thread_fold4_final_warp_reduce":
                    raise RuntimeError(
                        "Stale group128 extension: rebuild the thread-local candidate with "
                        "python setup_int4.py --group128-only build_ext --inplace"
                    )
                path = Path(module.__file__).resolve()
                report["extension_artifacts"][name] = {
                    "module": fn.__module__, "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                if name in WARP_CONFIGS:
                    report["extension_artifacts"][name].update(
                        symbol=fn.__name__, warps=WARP_CONFIGS[name], threads=WARP_CONFIGS[name] * 32)
                if implementation is not None:
                    report["extension_artifacts"][name]["implementation"] = implementation
                functions[name] = cuda_callable(torch, fn, args.output_contract)
        for case in CASE_GROUPS.get(args.case, (args.case,)):
            result = run_case(torch, case, functions, args, references)
            report["cases"].append(result)
            print(json.dumps({key: result[key] for key in ("case", "summary", "paired_comparisons", "median_paired_ratio")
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
