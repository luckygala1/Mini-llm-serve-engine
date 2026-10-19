import sys
sys.path.append("../")

import time
import torch

from transformers import AutoTokenizer

from run import build_engine

from mini_llm.engine.sequence import Sequence
from mini_llm.sampling_params import SamplingParams



MODEL="/workspace/models/Qwen2.5-0.5B-Instruct"


def sync():
    torch.cuda.synchronize()


engine = build_engine(
    MODEL,
    "cuda"
)


tokenizer = AutoTokenizer.from_pretrained(
    MODEL
)


prompt="解释一下 CUDA 和 GPU 架构"


prompt_ids = tokenizer.apply_chat_template(
    [
        {
            "role":"user",
            "content":prompt
        }
    ],
    tokenize=True,
    add_generation_prompt=True
)


if hasattr(prompt_ids,"input_ids"):
    prompt_ids=prompt_ids.input_ids


if isinstance(prompt_ids[0],list):
    prompt_ids=prompt_ids[0]


seq=Sequence(
    0,
    prompt,
    list(prompt_ids),
    max_new_tokens=128,
    stop_token_ids=()
)


torch.cuda.reset_peak_memory_stats()


engine.add_request(seq)


start=time.perf_counter()

first_token=None


while not seq.is_finished:

    engine.step(
        SamplingParams(
            temperature=0
        )
    )


    if (
        first_token is None
        and len(seq.output_token_ids)>0
    ):
        sync()
        first_token=time.perf_counter()


sync()

end=time.perf_counter()


total=end-start


output_tokens=len(
    seq.output_token_ids
)


ttft=first_token-start


tpot=(total-ttft)/max(
    output_tokens-1,
    1
)


throughput=output_tokens/total


memory=torch.cuda.max_memory_allocated()/1024**3


print("="*40)

print("Prompt tokens:",
      len(prompt_ids))

print("Output tokens:",
      output_tokens)

print(
    "TTFT(ms):",
    ttft*1000
)

print(
    "TPOT(ms):",
    tpot*1000
)

print(
    "Throughput(tokens/s):",
    throughput
)

print(
    "Peak Memory(GB):",
    memory
)