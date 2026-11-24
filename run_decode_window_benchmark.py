"""Paired steady-state Decode window benchmark; load the real model only once.

This measures synchronous engine throughput, including one readback per window.
It does not measure first-token latency, per-token streaming latency or pure GPU
kernel time. Run the tiny CUDA correctness tests before this benchmark.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _git_state():
    try:
        return {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"unavailable": str(exc)}


def _stats_delta(before, after):
    return {key: int(after[key] - before.get(key, 0)) for key in after}


def _run_trial(engine, prompt_ids, args, *, seq_id, window_size, torch):
    from mini_llm.engine.sequence import Sequence, SequenceStatus
    from mini_llm.sampling_params import SamplingParams

    runner = engine.model_runner
    # One extra output keeps automatic request/session teardown outside timing.
    seq = Sequence(seq_id, "fixed window benchmark", list(prompt_ids),
                   max_new_tokens=1 + args.warmup_decode_steps + args.decode_steps + 1,
                   stop_token_ids=())
    engine.add_request(seq)
    sampling = SamplingParams(temperature=0)
    completed_result = None
    try:
        prefill_calls = 0
        while not seq.output_token_ids:
            engine.step(sampling)
            prefill_calls += 1
            if prefill_calls > len(prompt_ids):
                raise RuntimeError("Prefill did not produce its first token within the bound")
        if len(seq.output_token_ids) != 1 or seq.num_computed_tokens != len(prompt_ids):
            raise RuntimeError("Expected one generated token after complete Prefill")

        def validate_window(result, count):
            if (result["execution"] != "graph_window"
                    or result["executed_decode_steps"] != count
                    or result["discarded_decode_tokens"] != 0
                    or len(result["sampled_token_lists"].get(seq_id, [])) != count):
                raise RuntimeError("Window was clipped, fell back, or discarded benchmark tokens")

        # Capture, allocator initialization, first table staging and readback are
        # excluded. Both variants then begin at exactly the same token position.
        remaining = args.warmup_decode_steps
        while remaining:
            count = min(window_size, remaining)
            validate_window(engine.step_decode_window(sampling, max_steps=count), count)
            remaining -= count

        start_position = seq.num_computed_tokens
        start_output_count = len(seq.output_token_ids)
        before = dict(runner.decode_graph_stats)
        torch.cuda.synchronize()
        # Retain results for validation outside timing. No per-window assertions,
        # finite checks or formatted logging are included in the timed loop.
        window_results = []
        started = time.perf_counter()
        remaining = args.decode_steps
        calls = 0
        while remaining:
            count = min(window_size, remaining)
            result = engine.step_decode_window(sampling, max_steps=count)
            window_results.append((result, count))
            remaining -= count
            calls += 1
        # Each window has already waited for its one output readback. There is
        # no additional per-token synchronize(), logging or finite-logit check.
        elapsed_ms = (time.perf_counter() - started) * 1000
        for result, count in window_results:
            validate_window(result, count)
        after = dict(runner.decode_graph_stats)
        delta = _stats_delta(before, after)
        if (delta["captures"] != 0 or delta["eager_fallbacks"] != 0
                or delta["replays"] != args.decode_steps
                or delta["windows"] != calls or delta["readbacks"] != calls):
            raise RuntimeError(f"Unexpected timed dispatch/readback counts: {delta}")
        if (seq.is_finished or seq.num_uncomputed_tokens != 1
                or seq.num_computed_tokens != start_position + args.decode_steps
                or runner.gdn_states.processed_tokens[seq_id] != seq.num_computed_tokens):
            raise RuntimeError("Window completion did not preserve the Decode state invariant")
        if len(seq.output_token_ids) - start_output_count != args.decode_steps:
            raise RuntimeError("Measured output count differs from requested Decode count")
        completed_result = {
            "seq_id": seq_id, "window_size": window_size,
            "start_position": start_position, "end_position": seq.num_computed_tokens,
            "decode_steps": args.decode_steps, "window_calls": calls,
            "wall_ms": elapsed_ms, "mean_tpot_ms": elapsed_ms / args.decode_steps,
            "tokens_per_second": args.decode_steps * 1000 / elapsed_ms,
            "stats_delta": delta, "generated_ids": list(seq.output_token_ids),
            "measured_generated_ids": list(seq.output_token_ids[start_output_count:]),
        }
        return completed_result
    finally:
        # Benchmark requests are deliberately one token short of automatic
        # completion. All successful window readbacks are complete before free.
        # A failed submission may still own pending GPU work: leave that failed
        # Runner intact, report the original error and abort this process.
        if completed_result is not None:
            runner.free_sequence(seq)
            seq.status = SequenceStatus.FINISHED
            seq.finish_reason = "benchmark_complete"
            if seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions:
                raise RuntimeError("Benchmark request did not release its KV/GDN/Graph resources")
            if runner.kv_cache.block_manager.used_block_ids:
                raise RuntimeError("Benchmark leaked physical KV blocks")
            completed_result.update(kv_released=True, gdn_released=True, graph_released=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-artifact", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=4,
                        help="Compare W=1 against this window size")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmup-decode-steps", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--prefill-chunk", type=int, default=16)
    parser.add_argument("--gemv-backend", choices=["baseline", "warp_reduce"], default="baseline",
                        help="Use this GEMV for both window sizes; this script compares windows, not kernels")
    parser.add_argument("--graph-max-blocks", type=int, default=0,
                        help="0 selects the smallest bucket covering this experiment")
    parser.add_argument("--graph-warmup-steps", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if min(args.pairs, args.decode_steps, args.warmup_decode_steps, args.block_size,
           args.num_blocks, args.prefill_chunk, args.graph_warmup_steps) <= 0:
        parser.error("Counts and capacities must be positive")
    if args.window_size < 2 or args.graph_max_blocks < 0:
        parser.error("window-size must be at least 2; graph-max-blocks must be nonnegative")

    result_dir = args.output_dir or ROOT / "results" / (
        "decode_window_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:6])
    result_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "passed": False, "stage": "preflight", "model_load_count": 0,
        "performance_claim": False, "git": _git_state(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "trials": [],
        "timing_scope": "steady-state synchronous engine windows including D2H and CPU output commit",
        "excluded": ["model load", "Prefill", "capture", "warmup", "request teardown"],
        "limitations": [
            "fixed-length single-request Greedy; EOS behavior is tested separately",
            "mean TPOT is amortized window throughput, not per-token streaming latency",
            "window W=1 uses the same output-history implementation as W>1",
            "no full-logit numerical equivalence or all-step finite check in timed region",
            "no GPU-idle or pure-kernel-time inference from wall-clock results",
        ],
    }
    print(f"Results: {result_dir}", flush=True)
    try:
        # This preflight precedes CUDA initialization/model allocation.
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        if processes.strip():
            raise RuntimeError("GPU compute process present; model load skipped")

        import torch
        from mini_llm.engine.hybrid_factory import build_hybrid_engine
        from mini_llm.ops.int4_linear import Int4Linear

        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 24 * 1024**3:
            raise RuntimeError("CUDA unavailable or less than 24 GiB free; loading skipped")
        artifact = torch.load(args.prompt_artifact, map_location="cpu", weights_only=True)
        prompt = artifact["input_ids"]
        if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.numel():
            raise ValueError("Expected a nonempty batch-one saved prompt")
        checkpoint_sha = hashlib.sha256((args.checkpoint / "quantized_index.json").read_bytes()).hexdigest()
        if artifact.get("checkpoint_index_sha256") != checkpoint_sha:
            raise ValueError("Prompt and checkpoint provenance differ")
        prompt_ids = [int(value) for value in prompt[0].tolist()]
        max_processed = len(prompt_ids) + args.warmup_decode_steps + args.decode_steps + 1
        required_blocks = math.ceil(max_processed / args.block_size)
        graph_max_blocks = args.graph_max_blocks or required_blocks
        if graph_max_blocks < required_blocks or args.num_blocks < required_blocks:
            raise ValueError("KV pool/Graph bucket cannot cover all benchmark positions")
        report.update(
            torch=str(torch.__version__), cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), checkpoint_index_sha256=checkpoint_sha,
            prompt_artifact_sha256=hashlib.sha256(args.prompt_artifact.read_bytes()).hexdigest(),
            prompt_ids=prompt_ids, graph_max_blocks=graph_max_blocks,
            env_cuda_arch=os.environ.get("TORCH_CUDA_ARCH_LIST"), stage="model_load",
        )
        engine, config = build_hybrid_engine(
            args.model, args.checkpoint, block_size=args.block_size, num_blocks=args.num_blocks,
            max_num_seqs=1, max_num_batched_tokens=args.prefill_chunk,
            attention_backend="graph_paged", decode_graph=True,
            gemv_backend=args.gemv_backend,
            graph_max_blocks=graph_max_blocks, graph_warmup_steps=args.graph_warmup_steps,
            graph_max_window_steps=args.window_size,
        )
        report.update(model_load_count=1, config=asdict(config), load=engine.load_report,
                      capabilities=engine.capabilities, stage="paired_benchmark")
        engine.model_runner.check_finite = False
        torch.cuda.reset_peak_memory_stats()
        reference_ids = None
        pair_ratios = []
        for pair in range(args.pairs):
            order = (1, args.window_size) if pair % 2 == 0 else (args.window_size, 1)
            pair_rows = {}
            for order_index, window_size in enumerate(order):
                row = _run_trial(engine, prompt_ids, args, seq_id=pair * 2 + order_index + 1,
                                 window_size=window_size, torch=torch)
                row.update(pair=pair, order_index=order_index)
                report["trials"].append(row)
                if reference_ids is None:
                    reference_ids = row["generated_ids"]
                if row["generated_ids"] != reference_ids:
                    raise RuntimeError("Exact generated-token agreement failed between trials")
                pair_rows[window_size] = row
                print(json.dumps({key: row[key] for key in
                                  ("pair", "window_size", "wall_ms", "mean_tpot_ms", "window_calls")}), flush=True)
            pair_ratios.append(pair_rows[1]["wall_ms"] / pair_rows[args.window_size]["wall_ms"])

        linears = [module for module in engine.model_runner.model.modules() if isinstance(module, Int4Linear)]
        counts = {key: sum(getattr(module, key) for module in linears)
                  for key in ("gemv_calls", "gemm_calls", "reference_calls")}
        if len(linears) != 401 or counts["reference_calls"]:
            raise RuntimeError("Unexpected INT4 module count or reference fallback")
        by_window = {}
        for window in (1, args.window_size):
            rows = [row for row in report["trials"] if row["window_size"] == window]
            values = [row["mean_tpot_ms"] for row in rows]
            by_window[str(window)] = {
                "mean_tpot_ms": statistics.mean(values), "median_tpot_ms": statistics.median(values),
                "min_tpot_ms": min(values), "max_tpot_ms": max(values),
            }
        report.update(
            passed=True, stage="complete", exact_generated_ids_match=True,
            summary=by_window, paired_wall_time_ratios_w1_over_window=pair_ratios,
            median_paired_wall_time_ratio=statistics.median(pair_ratios),
            int4_modules=len(linears), python_linear_call_counts=counts,
            python_linear_call_counts_note="Python counters exclude replayed kernels",
            decode_graph=dict(engine.model_runner.decode_graph_stats),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
        )
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        (result_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
    finally:
        (result_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report: {result_dir / 'report.json'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
