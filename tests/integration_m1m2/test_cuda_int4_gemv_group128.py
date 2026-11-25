"""Small g128 indexing/Graph checks; CPU skips are not GPU acceptance."""
import pytest
import torch

from mini_llm.ops.int4_linear import extension


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")


def inputs(n, k, group=128):
    # Binary-exact inputs keep these small dot products exact in FP32. Random
    # nibbles/x distinguish the two halves of a group and low/high nibble order.
    generator = torch.Generator().manual_seed(20261125 + k + group)
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=generator)
    q = codes[:, 0::2] | (codes[:, 1::2] << 4)
    groups = (k + group - 1) // group
    index = torch.arange(n * groups).reshape(n, groups)
    scale = ((index % 7 + 1).float() / 64).bfloat16()
    minimum = (-((index * 3) % 11 + 1).float() / 64).bfloat16()
    x = (torch.randint(-8, 9, (k,), generator=generator).float() / 8).bfloat16()

    # Independent reference: unpack the actual bytes and perform a CPU FP64
    # dot product, without the candidate's per-warp/group-folding reduction.
    unpacked = torch.empty((n, k), dtype=torch.float64)
    unpacked[:, 0::2] = q & 15
    unpacked[:, 1::2] = q >> 4
    weight = (unpacked * scale.double().repeat_interleave(group, dim=1)[:, :k]
              + minimum.double().repeat_interleave(group, dim=1)[:, :k])
    return q, scale, minimum, x, weight


@pytest.fixture(params=["gemv_group128", "gemv_group128_w4", "gemv_group128_w8", "gemv_group128_w16",
                        "gemv_group128_warp_row", "gemv_group128_vec4"])
def fn(request):
    return extension(request.param)


@pytest.mark.parametrize("k", [128, 1152, 5120],
                         ids=["idle_warps", "nine_groups_uneven_warps", "real_k_multiple_rounds"])
@torch.inference_mode()
def test_group128_matches_cpu_dot_product(k, fn):
    n = 17
    q, scale, minimum, x, weight = inputs(n, k)
    expected = (weight @ x.double()).float()
    result = fn(
        q.cuda(), scale.cuda(), minimum.cuda(), x.cuda(), 128,
    )
    assert result.shape == (n,) and result.dtype == torch.float32
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_group128_nondefault_stream_and_two_graph_inputs(fn):
    n, k = 17, 5120
    q, scale, minimum, x, weight = inputs(n, k)
    q, scale, minimum = q.cuda(), scale.cuda(), minimum.cuda()
    host_inputs = [x, -x / 2]
    expected = [(weight @ value.double()).float() for value in host_inputs]
    assert not torch.equal(expected[0], expected[1])
    device_inputs = [value.cuda() for value in host_inputs]
    static_x = device_inputs[0].clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(q, scale, minimum, static_x, 128)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn(q, scale, minimum, static_x, 128)
    assert output.shape == (n,) and output.dtype == torch.float32

    observed = []
    for device_x, reference in zip(device_inputs, expected):
        with torch.cuda.stream(stream):
            static_x.copy_(device_x)
            graph.replay()
        stream.synchronize()
        value = output.cpu()
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
        observed.append(value)
    assert not torch.equal(observed[0], observed[1])


@torch.inference_mode()
def test_group128_rejects_other_groups_and_partial_group(fn):
    # Otherwise-valid tensors ensure the specialized contract, rather than a
    # dtype/shape mismatch, rejects these unsupported inputs before any launch.
    for k, group in [(128, 64), (130, 128)]:
        q, scale, minimum, x, _ = inputs(3, k, group)
        with pytest.raises(RuntimeError, match="group_size|divisible|128"):
            fn(q.cuda(), scale.cuda(), minimum.cuda(), x.cuda(), group)


@pytest.mark.parametrize("misalign", ["weight", "activation"])
def test_vec4_rejects_unaligned_contiguous_views(misalign):
    q, scale, minimum, x, _ = inputs(3, 128)
    q, scale, minimum, x = (a.cuda() for a in (q, scale, minimum, x))
    def offset_view(t):
        return t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)
    with pytest.raises(RuntimeError, match="aligned"):
        extension("gemv_group128_vec4")(offset_view(q) if misalign == "weight" else q,
            scale, minimum, offset_view(x) if misalign == "activation" else x, 128)
