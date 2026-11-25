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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_gated_norm_rounding_graph_and_gate_changes():
    gen = torch.Generator(device="cuda").manual_seed(928)
    def sample():
        return torch.randn((48, 128), generator=gen, device="cuda", dtype=torch.bfloat16)
    x, gate = sample(), sample()
    norm = RMSNorm(128, 1e-6, gated=True).to("cuda", torch.bfloat16)
    norm.weight.copy_(sample()[0])
    cases = [(x.clone(), gate.clone()), (x.clone(), -gate), (torch.zeros_like(x), gate * 16)]
    refs = [norm(v, g) for v, g in cases]
    norm.fuse_gdn_norm = True
    norm(x, gate)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = norm(x, gate)
    for (v, g), ref in zip(cases, refs):
        x.copy_(v)
        gate.copy_(g)
        graph.replay()
        torch.testing.assert_close(y, ref, atol=1e-6, rtol=0.008)
