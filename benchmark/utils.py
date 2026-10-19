
import time
import torch

def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

def measure_result(start, first_token, end, output_tokens):
    total = end - start
    ttft = first_token - start
    return {
        "TTFT(ms)": ttft * 1000,
        "TPOT(ms)": ((total - ttft) / max(output_tokens - 1, 1)) * 1000,
        "tokens/s": output_tokens / total,
        "tokens": output_tokens,
    }
