"""Mini-vLLM Prefix Cache TTFT A/B benchmark (no engine source modification).

Save as PROJECT_ROOT/benchmark/benchmark_prefix_ttft_ab.py.
Run: python benchmark/benchmark_prefix_ttft_ab.py --lengths 512 1024 2048 --repeats 3

Compares Request B with an identical prompt in two *separate*, warmed-up
engines: OFF (no prefix reuse) and ON (reuse Request A's cached KV blocks).
Measures actual GPU-synchronized time to first generated token and captures
scheduler-reported cached tokens / scheduled tokens before completion frees them.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoTokenizer
from run import build_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams


def encode(tokenizer, prompt: str) -> list[int]:
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_tensors=None,
    )
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if isinstance(out, torch.Tensor):
        out = out.tolist()
    if out and isinstance(out[0], list):
        if len(out) != 1:
            raise ValueError("Unexpected multi-prompt tokenizer output")
        out = out[0]
    if not isinstance(out, list) or not all(isinstance(x, int) for x in out):
        raise TypeError(f"Expected list[int], got {type(out)}")
    return out


def common_prefix_count(a: list[int], b: list[int]) -> int:
    result = 0
    for x, y in zip(a, b):
        if x != y:
            break
        result += 1
    return result


def make_pair(tokenizer, target: int, trial: int):
    # Unique marker near the front prevents A from accidentally reusing an
    # entire earlier trial. Both A and B share exactly the same long text.
    unique = f"Benchmark group {target}, repetition {trial}; unique marker {trial * 271 + target}. "
    paragraph = (
        "CUDA GPU scheduling involves thread blocks, warps, SMs, registers, "
        "shared memory, L2 cache, global memory, memory coalescing, "
        "kernel launches and inference prefill. "
    )
    repeats = max(1, target // 30)
    for _ in range(25):
        shared = unique + paragraph * repeats
        a = shared + " Question A: Explain GPU occupancy and the role of registers."
        b = shared + " Question B: Explain memory coalescing and L2 cache locality."
        ids_a, ids_b = encode(tokenizer, a), encode(tokenizer, b)
        if min(len(ids_a), len(ids_b)) >= target:
            return (a, ids_a), (b, ids_b)
        repeats = int(repeats * 1.2) + 1
    raise RuntimeError(f"Could not construct prompt >= {target} tokens")


def get_bm(engine):
    bm = engine.scheduler.block_manager
    runner_bm = engine.model_runner.kv_cache.block_manager
    if bm is None or bm is not runner_bm:
        raise RuntimeError("Scheduler and runner must share the same BlockManager")
    return bm


def run_one(engine, seq: Sequence, max_steps: int = 32) -> dict:
    """Measure true synchronized TTFT, including admission and first sampling.

    Scheduler instrumentation is local to this function and is restored even if
    the engine raises. This captures cached-token counts BEFORE free() resets them.
    """
    scheduler = engine.scheduler
    original_schedule = scheduler.schedule
    events = []

    def observed_schedule():
        out = original_schedule()
        n = out.num_scheduled_tokens.get(seq.seq_id)
        if n is not None:
            events.append((int(seq.num_cached_tokens), int(n)))
        return out

    scheduler.schedule = observed_schedule
    sampling = SamplingParams(temperature=0)
    first = None
    steps = 0
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        engine.add_request(seq)  # CRITICAL: do not omit or the loop never finishes.
        with torch.inference_mode():
            for steps in range(1, max_steps + 1):
                engine.step(sampling)
                if seq.output_token_ids:
                    torch.cuda.synchronize()
                    first = time.perf_counter()
                    break
                if seq.is_finished:
                    raise RuntimeError("Request finished without producing a token")
            if first is None:
                raise RuntimeError(
                    f"No token after {max_steps} steps; "
                    f"scheduled events={events}, waiting={len(scheduler.waiting)}, "
                    f"running={len(scheduler.running)}"
                )
    finally:
        scheduler.schedule = original_schedule
    if not events:
        raise RuntimeError("Request was never scheduled")
    if len(seq.output_token_ids) != 1 or not seq.is_finished:
        raise RuntimeError("Benchmark expected exactly one output token and a finished request")
    return {
        "ttft_ms": (first - start) * 1000,
        "cached_tokens": events[0][0],
        "scheduled_prefill_tokens": sum(n for _, n in events),
        "first_step_tokens": events[0][1],
        "prompt_tokens": seq.num_prompt_tokens,
        "output_token_id": seq.output_token_ids[0],
        "steps": steps,
    }


def create_engine(model, tokenizer, name: str):
    engine = build_engine(model, "cuda")
    bm = get_bm(engine)
    # Warm up the model WITHOUT recording any prefix hashes, including the
    # common ChatML template header. Then flip to the target cache state.
    bm.enable_prefix_cache = False
    warm = "Warm-up text on the GPU for Qwen model inference."
    seq = Sequence(
        seq_id=1, prompt=warm, prompt_token_ids=encode(tokenizer, warm),
        max_new_tokens=1, stop_token_ids=(),
    )
    run_one(engine, seq)
    bm.enable_prefix_cache = (name == "ON")
    print(f"Initialized {name}: effective prefix_cache={bm.enable_prefix_cache}", flush=True)
    return engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/workspace/models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--csv", default=str(ROOT / "benchmark" / "prefix_ttft_ab.csv"))
    args = p.parse_args()
    if args.repeats < 1 or any(n < 64 or n > 3500 for n in args.lengths):
        p.error("--repeats must be >=1, --lengths must be between 64 and 3500")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    print("GPU:", torch.cuda.get_device_name(), flush=True)
    print("Model:", args.model, flush=True)
    print("TTFT definition: admission -> first sampled token, synchronized GPU", flush=True)
    print("One output token per request; A primes B, OFF / ON use separate engines", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engines = {
        "OFF": create_engine(args.model, tokenizer, "OFF"),
        "ON": create_engine(args.model, tokenizer, "ON"),
    }
    next_ids = {"OFF": 2, "ON": 2}
    records = []

    for target in args.lengths:
        print(f"\n========== Target context >= {target} tokens ==========", flush=True)
        for trial in range(args.repeats):
            (prompt_a, ids_a), (prompt_b, ids_b) = make_pair(tokenizer, target, trial)
            shared = common_prefix_count(ids_a, ids_b)
            block_size = get_bm(engines["ON"]).block_size
            expected_blocks = (min(shared, len(ids_b) - 1) // block_size) * block_size
            # Alternate execution order to reduce clock / drift bias.
            order = ["OFF", "ON"] if trial % 2 == 0 else ["ON", "OFF"]
            paired = {}
            for name in order:
                eng = engines[name]
                bm = get_bm(eng)
                if bm.enable_prefix_cache != (name == "ON"):
                    raise AssertionError(f"Cache state unexpectedly changed in {name}")
                a_seq = Sequence(
                    seq_id=next_ids[name], prompt=prompt_a, prompt_token_ids=ids_a,
                    max_new_tokens=1, stop_token_ids=(),
                )
                next_ids[name] += 1
                a_result = run_one(eng, a_seq)
                b_seq = Sequence(
                    seq_id=next_ids[name], prompt=prompt_b, prompt_token_ids=ids_b,
                    max_new_tokens=1, stop_token_ids=(),
                )
                next_ids[name] += 1
                b_result = run_one(eng, b_seq)
                paired[name] = (a_result, b_result)
                print(
                    f"  trial={trial + 1} {name}: B_TTFT={b_result['ttft_ms']:.2f}ms, "
                    f"B_cached={b_result['cached_tokens']}, "
                    f"B_prefill_scheduled={b_result['scheduled_prefill_tokens']}, "
                    f"A_TTFT={a_result['ttft_ms']:.2f}ms",
                    flush=True,
                )
            off = paired["OFF"][1]
            on = paired["ON"][1]
            if off["cached_tokens"] != 0:
                raise RuntimeError("Cache OFF unexpectedly reported cached tokens")
            if on["cached_tokens"] <= 0 or on["cached_tokens"] > expected_blocks:
                raise RuntimeError(
                    f"Unexpected B cached tokens={on['cached_tokens']}; "
                    f"expected range [1, {expected_blocks}]"
                )
            if off["scheduled_prefill_tokens"] != off["prompt_tokens"]:
                raise RuntimeError("Cache OFF did not schedule all prompt tokens")
            if on["scheduled_prefill_tokens"] != on["prompt_tokens"] - on["cached_tokens"]:
                raise RuntimeError("Cache ON skipped-token accounting mismatch")
            correct = off["output_token_id"] == on["output_token_id"]
            if not correct:
                print("  WARNING: OFF/ON first output token differs! Check KV correctness.", flush=True)
            print(
                f"  prompt A/B={len(ids_a)}/{len(ids_b)}, shared={shared}, "
                f"theoretical max whole-block hit={expected_blocks}, "
                f"B first-token match={correct}",
                flush=True,
            )
            records.append({
                "target_length": target, "trial": trial + 1,
                "prompt_tokens_b": len(ids_b), "shared_prefix_tokens": shared,
                "theoretical_max_cached": expected_blocks,
                "cache_off_ttft_ms": round(off["ttft_ms"], 3),
                "cache_on_ttft_ms": round(on["ttft_ms"], 3),
                "cache_on_hit_tokens": on["cached_tokens"],
                "cache_off_scheduled_prefill_tokens": off["scheduled_prefill_tokens"],
                "cache_on_scheduled_prefill_tokens": on["scheduled_prefill_tokens"],
                "output_token_match": correct,
            })

    print("\n================ TTFT results (median, Request B) ================")
    for target in args.lengths:
        subset = [r for r in records if r["target_length"] == target]
        off = statistics.median(x["cache_off_ttft_ms"] for x in subset)
        on = statistics.median(x["cache_on_ttft_ms"] for x in subset)
        speedup = off / on if on > 0 else float("nan")
        reduction = (off - on) * 100 / off if off > 0 else float("nan")
        hits = statistics.median(x["cache_on_hit_tokens"] for x in subset)
        same = all(x["output_token_match"] for x in subset)
        print(
            f"context~{target}: OFF={off:.2f}ms  ON={on:.2f}ms  "
            f"speedup={speedup:.2f}x  TTFT_reduction={reduction:.1f}%  "
            f"cached={hits:g} tokens  first_token_equal={same}",
            flush=True,
        )
        if speedup <= 1:
            print("  NOTE: No measured TTFT improvement at this length.", flush=True)
        if not same:
            print("  NOTE: Do not claim equivalent outputs without further validation.", flush=True)

    path = Path(args.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print("Saved raw data:", path, flush=True)


if __name__ == "__main__":
    main()
