"""
Single-request Qwen2.5 smoke runner.
No transformers.generate().
"""

import argparse
import torch

from transformers import AutoConfig, AutoTokenizer

from mini_llm.attention.naive import NaivePagedAttentionBackend

from mini_llm.engine.block_manager import BlockManager
from mini_llm.engine.kv_cache_manager import (
    KVCacheConfig,
    KVCacheManager
)
from mini_llm.engine.scheduler import Scheduler
from mini_llm.engine.model_runner import ModelRunner
from mini_llm.engine.llm_engine import LLMEngine
from mini_llm.engine.sequence import Sequence
from mini_llm.engine.engine_factory import build_engine
from mini_llm.sampler import Sampler
from mini_llm.sampling_params import SamplingParams

from mini_llm.models.qwen2_5.model import Qwen2ForCausalLM
from mini_llm.models.qwen2_5.loader import load_qwen2_weights



def build_engine(
    model_path,
    device,
    block_size=16,
    num_blocks=512
):

    config = AutoConfig.from_pretrained(
        model_path
    )


    dtype = (
        torch.bfloat16
        if device.startswith("cuda")
        else torch.float32
    )


    backend = NaivePagedAttentionBackend()


    model = Qwen2ForCausalLM(
        config,
        backend
    )


    load_qwen2_weights(
        model,
        model_path
    )


    model = (
        model
        .to(
            device=device,
            dtype=dtype
        )
        .eval()
    )


    block_manager = BlockManager(
        num_blocks,
        block_size,
        enable_prefix_cache=True
    )


    kv_manager = KVCacheManager(
        KVCacheConfig(

            num_layers=config.num_hidden_layers,

            num_blocks=num_blocks,

            block_size=block_size,

            num_kv_heads=config.num_key_value_heads,

            head_dim=getattr(
                config,
                "head_dim",
                config.hidden_size //
                config.num_attention_heads
            ),

            dtype=dtype,

            device=device,
        ),

        block_manager
    )


    scheduler = Scheduler(

        max_num_seqs=32,

        max_num_batched_tokens=4096,

        block_manager=block_manager

    )


    runner = ModelRunner(

        model,

        kv_manager,

        device=device

    )


    engine = LLMEngine(

        scheduler,

        runner,

        Sampler()

    )


    return engine



def encode_prompt(tokenizer, prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]


    prompt_ids = tokenizer.apply_chat_template(

        messages,

        tokenize=True,

        add_generation_prompt=True,

        return_tensors=None

    )


    # transformers 新版本兼容
    if hasattr(prompt_ids, "input_ids"):

        prompt_ids = prompt_ids.input_ids


    # 防止返回 [[...]]
    if (
        len(prompt_ids) > 0
        and isinstance(prompt_ids[0], list)
    ):

        prompt_ids = prompt_ids[0]


    return list(prompt_ids)



def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--model",
        required=True
    )


    parser.add_argument(
        "--prompt",
        default="解释一下 CUDA 是什么。"
    )


    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64
    )


    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0
    )


    args = parser.parse_args()



    tokenizer = AutoTokenizer.from_pretrained(
        args.model
    )


    prompt_ids = encode_prompt(
        tokenizer,
        args.prompt
    )


    engine = build_engine(
    args.model,
    args.device
)


    config = AutoConfig.from_pretrained(
        args.model
    )


    eos_ids = []


    eos = getattr(
        config,
        "eos_token_id",
        None
    )


    if eos is not None:

        if isinstance(eos, list):
            eos_ids.extend(eos)

        else:
            eos_ids.append(eos)



    # Qwen chat template结束token
    im_end = tokenizer.convert_tokens_to_ids(
        "<|im_end|>"
    )


    if isinstance(im_end, int) and im_end >= 0:

        eos_ids.append(im_end)



    seq = Sequence(

        0,

        args.prompt,

        prompt_ids,

        max_new_tokens=args.max_new_tokens,

        stop_token_ids=tuple(
            set(eos_ids)
        )

    )



    engine.add_request(
        seq
    )


    with torch.inference_mode():

        while not seq.is_finished:

            engine.step(

                SamplingParams(
                    temperature=args.temperature
                )

            )



    print(
        "Prompt tokens:",
        seq.num_prompt_tokens
    )


    print(
        "Output:",
        tokenizer.decode(
            seq.output_token_ids,
            skip_special_tokens=True
        )
    )


    print(
        "Finish:",
        seq.finish_reason
    )


    print(
        "Completion tokens:",
        len(seq.output_token_ids)
    )



if __name__ == "__main__":

    main()