"""One bounded upstream-reference Graph check; no model or checkpoint loads."""
import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

from reference_backends.tokenrush import DEFAULT_REFERENCE_SOURCE, TokenRushReference
from test_cuda_int4_gemv_warp_reduce import inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")


@torch.inference_mode()
def test_tokenrush_reference_nondefault_stream_and_two_graph_inputs():
    source = Path(os.environ.get("TOKENRUSH_SOURCE", str(DEFAULT_REFERENCE_SOURCE)))
    reference = TokenRushReference(source)
    n, k = 17, 5120  # Exercise N masking; all upstream BLOCK_K choices divide K.
    q, scale, minimum, x, weight = inputs(n, k, 128)
    q, scale, minimum = q.cuda(), scale.cuda(), minimum.cuda()
    host_inputs = [x, -x / 2]
    device_inputs = [value.cuda() for value in host_inputs]
    static_x = device_inputs[0].clone()
    args = q, scale, minimum, static_x, 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference.prepare(args)  # JIT/autotune must finish before capture.
        eager = reference(*args)
    stream.synchronize()
    expected = (weight @ host_inputs[0].double()).bfloat16()
    torch.testing.assert_close(eager.cpu(), expected, rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = reference(*args)
    assert output.shape == (n,) and output.dtype == torch.bfloat16
    for host_x, device_x in zip(host_inputs, device_inputs):
        with torch.cuda.stream(stream):
            static_x.copy_(device_x)
            graph.replay()
        stream.synchronize()
        expected = (weight @ host_x.double()).bfloat16()
        # Binary-exact fixtures isolate indexing/state errors. Random benchmark
        # comparisons separately use a tolerance for FP32 regrouping + BF16.
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
