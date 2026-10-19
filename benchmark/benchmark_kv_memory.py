import sys
sys.path.append("../")

import torch
from transformers import AutoTokenizer

from run import build_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams


MODEL="/workspace/models/Qwen2.5-0.5B-Instruct"


def encode(tokenizer, text):

    ids = tokenizer.apply_chat_template(
        [
            {
                "role":"user",
                "content":text
            }
        ],
        tokenize=True,
        add_generation_prompt=True
    )


    if hasattr(ids, "input_ids"):
        ids = ids.input_ids


    if isinstance(ids[0], list):
        ids = ids[0]


    return list(ids)



def test_context(length):

    engine = build_engine(
        MODEL,
        "cuda"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL
    )


    prompt = (
        "Explain CUDA and GPU architecture. "
        * length
    )


    input_ids = encode(
        tokenizer,
        prompt
    )


    print(
        "Real prompt tokens:",
        len(input_ids)
    )


    seq = Sequence(
        0,
        prompt,
        input_ids,
        max_new_tokens=16,
        stop_token_ids=()
    )


    torch.cuda.reset_peak_memory_stats()


    engine.add_request(seq)


    while not seq.is_finished:

        engine.step(
            SamplingParams(
                temperature=0
            )
        )


    torch.cuda.synchronize()


    memory = (
        torch.cuda.max_memory_allocated()
        /
        1024**3
    )


    print("="*40)
    print(
        "Context repeat:",
        length
    )
    print(
        "Prompt tokens:",
        seq.num_prompt_tokens
    )
    print(
        "Peak Memory GB:",
        memory
    )



for x in [10,50,100,200]:

    test_context(x)