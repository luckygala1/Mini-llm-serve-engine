import sys
sys.path.append("../")


import time
import torch

from transformers import AutoTokenizer

from run import build_engine

from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams



MODEL="/workspace/models/Qwen2.5-0.5B-Instruct"



def encode(tokenizer,text):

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


    if hasattr(ids,"input_ids"):
        ids = ids.input_ids


    if isinstance(ids[0],list):
        ids=ids[0]


    return list(ids)



def run_request(engine,seq):


    torch.cuda.synchronize()

    start=time.perf_counter()


    first=None


    while not seq.is_finished:

        engine.step(
            SamplingParams(
                temperature=0
            )
        )


        if (
            first is None
            and len(seq.output_token_ids)>0
        ):

            torch.cuda.synchronize()

            first=time.perf_counter()



    torch.cuda.synchronize()

    end=time.perf_counter()


    return {
        "TTFT(ms)":(first-start)*1000,
        "Total(ms)":(end-start)*1000,
        "Prompt tokens":seq.num_prompt_tokens
    }





engine=build_engine(
    MODEL,
    "cuda"
)


tokenizer=AutoTokenizer.from_pretrained(
    MODEL
)



prefix="""
You are an expert AI assistant.

Explain CUDA architecture in detail.
Discuss:
1. CUDA Core
2. SM
3. Warp
4. Memory hierarchy
5. Tensor Core
""" * 20



requests=[

prefix+
"""
Question:
What is CUDA?
""",

prefix+
"""
Question:
What is Tensor Core?
"""
]



for i,prompt in enumerate(requests):


    seq=Sequence(

        i,

        prompt,

        encode(
            tokenizer,
            prompt
        ),

        max_new_tokens=32,

        stop_token_ids=()

    )


    print(
        "\nRequest",
        i
    )


    print(
        run_request(
            engine,
            seq
        )
    )