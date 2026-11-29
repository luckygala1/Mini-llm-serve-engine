"""Packing preserves BF16 bit patterns and the eager LM Head path."""
import pytest
import torch
from torch.nn import functional as F

from mini_llm.ops.bf16_lm_head import PackedBF16Head

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Packed BF16 LM Head requires SM120",
)


def test_unpack_preserves_every_bf16_bit_pattern():
    raw = torch.arange(40 * 5120, dtype=torch.int32).remainder(65536).to(torch.int16)
    weight = raw.view(torch.bfloat16).view(40, 5120)
    head = PackedBF16Head(weight, "cuda")
    assert not list(head.parameters())
    assert set(dict(head.named_buffers())) == {
        "sign_mantissa", "exponent_codes", "escape_groups", "escape_exponents",
    }
    assert torch.equal(head.unpack().cpu().view(torch.int16).reshape(-1), raw)


def test_eager_and_decode_capture_with_updated_input():
    rng = torch.Generator().manual_seed(19)
    weight = torch.randn((64, 5120), generator=rng, dtype=torch.bfloat16)
    original = weight.cuda()
    head = PackedBF16Head(weight, "cuda")
    x = torch.randn((4, 5120), generator=rng, dtype=torch.bfloat16).cuda()
    assert torch.equal(head(x).view(torch.int16), F.linear(x, original).view(torch.int16))
    static = torch.empty((1, 5121), dtype=x.dtype, device=x.device)[:, 1:]
    static.copy_(x[:1])
    assert static.is_contiguous() and static.storage_offset() == 1
    for _ in range(2):
        head.forward_decode(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = head.forward_decode(static)
    for row in x:
        static.copy_(row.unsqueeze(0))
        graph.replay()
        assert torch.equal(output.view(torch.int16), head.forward_decode(row[None]).view(torch.int16))
        assert torch.isfinite(output).all()


def test_pack_without_escapes():
    common_exponent = 120
    words = torch.arange(4 * 5120, dtype=torch.int16) & 127
    weight = (words | (common_exponent << 7)).view(torch.bfloat16).reshape(4, 5120)
    head = PackedBF16Head(weight, "cuda")
    assert head.escape_exponents.numel() == 0
    assert torch.equal(head.unpack().cpu().view(torch.int16), weight.view(torch.int16))
