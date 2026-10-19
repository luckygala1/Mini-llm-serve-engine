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
        ids=ids.input_ids

    if isinstance(ids[0],list):
        ids=ids[0]

    return list(ids)



def run_batch(batch_size):

    engine = build_engine(
        MODEL,
        "cuda"
    )

    tokenizer=AutoTokenizer.from_pretrained(
        MODEL
    )


    seqs=[]


    for i in range(batch_size):

        seq=Sequence(
            i,
            f"Explain CUDA architecture. Request {i}",
            encode(
                tokenizer,
                f"Explain CUDA architecture. Request {i}"
            ),
            max_new_tokens=128,
            stop_token_ids=()
        )

        engine.add_request(seq)

        seqs.append(seq)



    torch.cuda.reset_peak_memory_stats()


    torch.cuda.synchronize()

    start=time.perf_counter()


    while not all(
        x.is_finished
        for x in seqs
    ):

        engine.step(
            SamplingParams(
                temperature=0
            )
        )


    torch.cuda.synchronize()

    end=time.perf_counter()


    total_tokens=sum(
        len(x.output_token_ids)
        for x in seqs
    )


    throughput=(
        total_tokens /
        (end-start)
    )


    memory=(
        torch.cuda.max_memory_allocated()
        /
        1024**3
    )


    print("="*40)

    print(
        "Batch:",
        batch_size
    )

    print(
        "Total tokens:",
        total_tokens
    )

    print(
        "Time(s):",
        end-start
    )

    print(
        "Throughput(tokens/s):",
        throughput
    )

    print(
        "Peak Memory(GB):",
        memory
    )



for b in [1,2,4,8]:

    run_batch(b)