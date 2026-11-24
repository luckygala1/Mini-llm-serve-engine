"""Only reduction-specific boundaries and Graph/stream compatibility; GPU required."""
import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear, extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")


def inputs(n, k, group):
    # Binary-exact values isolate indexing/reduction bugs from FP32 rounding.
    codes = (torch.arange(n * k).reshape(n, k) % 16).to(torch.uint8)
    q = torch.zeros((n, (k + 1) // 2), dtype=torch.uint8)
    q[:] = codes[:, 0::2]
    q[:, :k // 2] |= codes[:, 1::2] << 4
    groups = (k + group - 1) // group
    s = ((torch.arange(n * groups).reshape(n, groups) % 3 + 1) / 32).bfloat16()
    m = ((torch.arange(n * groups).reshape(n, groups) % 4) / 64 - 0.125).bfloat16()
    x = (((torch.arange(k) % 17).float() - 8) / 8).bfloat16()
    weight = (codes.double() * s.double().repeat_interleave(group, dim=1)[:, :k]
              + m.double().repeat_interleave(group, dim=1)[:, :k])
    return q, s, m, x, weight


@pytest.mark.parametrize("k,group", [(128, 128), (35, 7)],
                         ids=["short_k_idle_threads", "odd_k_and_group_boundary"])
@torch.inference_mode()
def test_warp_reduction_keeps_tail_and_group_contract(k, group):
    q, s, m, x, weight = inputs(7, k, group)
    args = (q.cuda(), s.cuda(), m.cuda(), x.cuda(), group)
    expected = (weight @ x.double()).float()
    baseline = extension("gemv")(*args)
    candidate = extension("gemv_warp_reduce")(*args)
    assert candidate.dtype == torch.float32
    torch.testing.assert_close(candidate.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)


@torch.inference_mode()
def test_warp_reduction_nondefault_stream_and_two_graph_inputs():
    n, k = 17, 5120
    q, s, m, x, weight = inputs(n, k, 128)
    bias = (torch.arange(n).float() / 16).bfloat16()
    layer = Int4Linear(q.cuda(), s.cuda(), m.cuda(), (n, k), 128, bias.cuda(),
                       gemv_backend="warp_reduce")
    host_inputs = [x.reshape(1, 1, k), (-x / 2).reshape(1, 1, k)]
    device_inputs = [value.cuda() for value in host_inputs]
    static_x = device_inputs[0].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer(static_x)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = layer(static_x)
    assert output.shape == (1, 1, n) and output.dtype == torch.bfloat16
    for host_x, device_x in zip(host_inputs, device_inputs):
        with torch.cuda.stream(stream):
            static_x.copy_(device_x)
            graph.replay()
        stream.synchronize()
        expected = (host_x.double() @ weight.T + bias.double()).bfloat16()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    assert layer.reference_calls == layer.gemm_calls == 0
