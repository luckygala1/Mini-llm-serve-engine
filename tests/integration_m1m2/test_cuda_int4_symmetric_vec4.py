import pytest
import torch

from mini_llm.ops.int4_linear import Int4Linear


@pytest.mark.skipif(not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Symmetric Vec4 tested on SM120")
def test_symmetric_vec4_requires_exact_minimum_and_matches_original():
    n, k = 5120, 17408
    generator = torch.Generator(device="cuda").manual_seed(19)
    q = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
    scale = torch.full((n, k // 128), 0.015625, dtype=torch.bfloat16, device="cuda")
    minimum = (-8 * scale.float()).bfloat16()
    options = dict(gemv_backend="decoder_mlp_head_vec4")
    original = Int4Linear(q, scale, minimum, (n,k), **options)
    symmetric = Int4Linear(q, scale, minimum, (n,k), symmetric_vec4=True, **options)
    assert original.decode_gemv_kind() == "gemv_group128_vec4"
    assert symmetric.decode_gemv_kind() == "gemv_group128_vec4_symmetric"
    x = torch.randn((1,k), dtype=torch.bfloat16, device="cuda", generator=generator)
    a = original(x, raw_gemv=True)
    b = symmetric(x, raw_gemv=True)
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    asymmetric = minimum.clone()
    asymmetric[0, 0] = 0
    with pytest.raises(ValueError, match="minimum == -8"):
        Int4Linear(q, scale, asymmetric, (n,k), symmetric_vec4=True, **options)
