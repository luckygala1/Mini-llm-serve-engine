import pytest
import torch

from mini_llm.models.qwen3_5.ops import RMSNorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_rmsnorm_two_replays():
    g = torch.Generator(device="cuda").manual_seed(927)
    def random():
        return torch.randn((1, 5120), generator=g, device="cuda", dtype=torch.bfloat16)
    norm = RMSNorm(5120, 1e-6).to("cuda", torch.bfloat16)
    norm.weight.copy_(random()[0])
    x = random()
    inputs = [random(), torch.zeros_like(x), random()*32]
    refs = [norm(v) for v in inputs]
    norm.fuse_decode_norm = True
    norm(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = norm(x)
    for v, ref in zip(inputs, refs):
        x.copy_(v)
        graph.replay()
        torch.testing.assert_close(y, ref, atol=1e-6, rtol=0.008)
