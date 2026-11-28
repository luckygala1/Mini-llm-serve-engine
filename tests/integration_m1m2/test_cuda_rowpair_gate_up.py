"""Paired-row gate/up keeps the model's symmetric per-row arithmetic."""
import pytest
import torch

from mini_llm.ops.int4_linear import extension


@pytest.mark.skipif(not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Row-paired gate/up is verified on SM120")
def test_symmetric_rowpair_is_bitwise_and_rejects_an_unpaired_row():
    n, k = 34, 5120
    generator = torch.Generator(device="cuda").manual_seed(27)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
    s = torch.rand((n, k // 128), dtype=torch.bfloat16, device="cuda", generator=generator)
    m = (-8 * s.float()).bfloat16()
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda", generator=generator)
    original = extension("gemv_group128_vec4_symmetric")
    paired = extension("gemv_group128_vec4_symmetric_rowpair")
    expected = original(q, s, m, x, 128)
    actual = paired(q, s, m, x, 128)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="even number of rows"):
        paired(q[:-1], s[:-1], m[:-1], x, 128)
