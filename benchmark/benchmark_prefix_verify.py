"""Mini-vLLM whole-block prefix cache A/B test.

Place in project_root/benchmark/ and run from any working directory.
It imports the already-working build_engine() from project_root/run.py and
controls the real scheduler's BlockManager without changing inference code.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import torch
from transformers import AutoTokenizer
from run import build_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams


def tokenize(tokenizer, prompt):
    encoded = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}],
        tokenize=True, add_generation_prompt=True, return_tensors=None,
    )
    if hasattr(encoded, 'input_ids'):
        encoded = encoded['input_ids']
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError('Expected a single encoded prompt')
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(x, int) for x in encoded):
        raise TypeError(f'Expected list[int] from tokenizer, got {type(encoded)}')
    return encoded


def run_one(engine, seq, limit=512):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    engine.add_request(seq)
    first_token = None
    cached_after_first_step = None
    allocated_after_first_step = None
    for step in range(limit):
        engine.step(SamplingParams(temperature=0.0))
        if step == 0:
            # BlockManager.free() resets seq.num_cached_tokens on completion;
            # save it now, immediately after the first scheduler admission.
            cached_after_first_step = seq.num_cached_tokens
            allocated_after_first_step = list(seq.block_table)
        if first_token is None and seq.output_token_ids:
            torch.cuda.synchronize()
            first_token = time.perf_counter()
        if seq.is_finished:
            break
    else:
        raise RuntimeError('Request exceeded step limit. Check scheduler progress.')
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    if first_token is None:
        raise RuntimeError('No output token generated')
    return {
        'ttft_ms': round((first_token - begin) * 1e3, 2),
        'total_ms': round(elapsed * 1e3, 2),
        'cache_hit_tokens': cached_after_first_step,
        'blocks_after_first_step': allocated_after_first_step,
        'prompt_tokens': seq.num_prompt_tokens,
        'output_tokens': len(seq.output_token_ids),
    }


def test_case(model_path, enabled, tokenizer):
    engine = build_engine(model_path, 'cuda')
    # Set the switch on the BlockManager that the real scheduler and runner use.
    bm = engine.scheduler.block_manager
    if bm is None or bm is not engine.model_runner.kv_cache.block_manager:
        raise RuntimeError('Scheduler and runner are not sharing the same BlockManager')
    bm.enable_prefix_cache = enabled
    print(f'\n=== Prefix Cache {"ON" if enabled else "OFF"} ===', flush=True)
    print('Effective BlockManager.enable_prefix_cache =', bm.enable_prefix_cache, flush=True)

    # Short warmup with unrelated text to avoid timing one-time GPU initialization.
    warm = 'Quick warmup: 1 + 1 = ?'
    warm_seq = Sequence(90, warm, tokenize(tokenizer, warm), max_new_tokens=2,
                        stop_token_ids=())
    run_one(engine, warm_seq)

    common = ('CUDA consists of kernels, warps, thread blocks, streaming multiprocessors, '
              'global memory and shared memory. ') * 5
    prompts = [common + 'Question A: What is a warp?',
               common + 'Question B: What is shared memory?']
    ids = [tokenize(tokenizer, text) for text in prompts]
    shared = 0
    for a,b in zip(ids[0], ids[1]):
        if a != b:
            break
        shared += 1
    print('Prompt token lengths:', [len(x) for x in ids],
          'Identical leading tokens:', shared,
          'Potential whole-block reuse:', (shared // bm.block_size) * bm.block_size,
          flush=True)
    results = []
    for i in range(2):
        seq = Sequence(seq_id=i + 1, prompt=prompts[i], prompt_token_ids=ids[i],
                       max_new_tokens=8, stop_token_ids=())
        result = run_one(engine, seq)
        results.append(result)
        print(f'Request {i}: TTFT={result["ttft_ms"]} ms, '
              f'cached_tokens={result["cache_hit_tokens"]}, '
              f'output_tokens={result["output_tokens"]}', flush=True)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='/workspace/models/Qwen2.5-0.5B-Instruct')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this benchmark')
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    off = test_case(args.model, False, tokenizer)
    gc.collect()
    torch.cuda.empty_cache()
    on = test_case(args.model, True, tokenizer)
    hit = on[1]['cache_hit_tokens']
    print('\n=== Verdict ===')
    print('Request B TTFT, cache OFF:', off[1]['ttft_ms'], 'ms')
    print('Request B TTFT, cache ON: ', on[1]['ttft_ms'], 'ms')
    print('Request B cached tokens: ', hit)
    if hit > 0:
        print('PASS: Whole-block prefix cache reuse observed.')
    else:
        print('FAIL: No cached prefix hit. Do not claim prefix acceleration.')


if __name__ == '__main__':
    main()
