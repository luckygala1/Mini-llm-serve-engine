"""Executed on the rented GPU after building; CPU skips are not GPU passes."""
import torch
import pytest
from mini_llm.ops.int4_linear import Int4Linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_migrated_cuda_and_reference_on_exact_power_two_inputs(rows):
    n, k, group = 7, 128, 128
    codes = (torch.arange(n * k).view(n, k) % 16).to(torch.uint8)
    q = codes[:, 0::2] | (codes[:, 1::2] << 4)
    s = torch.full((n, 1), 0.03125, dtype=torch.bfloat16)
    m = torch.full_like(s, -0.125)
    x = ((torch.arange(rows * k).reshape(rows, k) % 8).float() / 8).bfloat16()
    ref = Int4Linear(q, s, m, (n, k), group, backend="reference")(x)
    op = Int4Linear(q.cuda(), s.cuda(), m.cuda(), (n, k), group)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    x_gpu = x.cuda()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = op(x_gpu)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    assert op.gemv_calls == (rows == 1)
    assert op.gemm_calls == (rows != 1)
    assert op.reference_calls == 0


def test_ordered_prefill_tiled_routing_boundaries():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    kind = gemm_kind("ordered_prefill_tiled", "layers.2.mlp.down_proj", (5120, 17408), 128)
    assert kind == "ordered_mlp_tiled"
    assert [gemm_kernel_for_rows(kind, n) for n in (2, 48, 49, 128, 129)] == [
        "ordered_bn32", "ordered_bn32", "ordered_bm32_bn32", "ordered_bm32_bn32", "ordered_bn32"]
    assert gemm_kind("ordered_prefill", "mlp.down_proj", (5120, 17408), 128) == "ordered_bn32"
    assert gemm_kind("ordered_prefill_tiled", "linear_attn.in_proj_z", (6144, 5120), 128) == "ordered_bn32"
    assert gemm_kind("ordered_prefill_tiled", "self_attn.o_proj", (5120, 17408), 128) == "bn32"


def test_ordered_prefill_down64_boundaries():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    backend = "ordered_prefill_down64"
    down = gemm_kind(backend, "layers.2.mlp.down_proj", (5120, 17408), 128)
    assert [gemm_kernel_for_rows(down, n) for n in (48, 49, 96, 97, 128, 129)] == [
        "ordered_bn32", "ordered_bm32_bn32", "ordered_bm32_bn32",
        "ordered_bm64_bn32", "ordered_bm64_bn32", "ordered_bn32"]
    gate = gemm_kind(backend, "mlp.gate_proj", (17408, 5120), 128)
    assert gemm_kernel_for_rows(gate, 97) == "ordered_bm32_bn32"
    assert gemm_kind(backend, "mlp.down_proj", (5120, 17408), 64) == "bn32"


def test_gdn_qkv_tiled_route():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    mode = "ordered_prefill_qkv_tiled"
    qkv = gemm_kind(mode, "layers.3.linear_attn.in_proj_qkv", (10240, 5120), 128)
    expected = set(range(49, 65)) | set(range(81, 129))
    actual = {rows for rows in range(2, 131) if gemm_kernel_for_rows(qkv, rows) == "ordered_bm32_bn32"}
    assert actual == expected
    assert gemm_kind(mode, "linear_attn.in_proj_qkv", (10240, 5120), 64) == "bn32"
    assert gemm_kind(mode, "linear_attn.in_proj_qkv", (5120, 5120), 128) == "bn32"
    assert gemm_kind(mode, "mlp.down_proj", (5120, 17408), 128) == "ordered_down_tiled"
    assert gemm_kind("ordered_prefill_down64", "linear_attn.in_proj_qkv", (10240, 5120), 128) == "ordered_bn32"


def test_gdn_out_tiled_route():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    mode = "ordered_prefill_gdn_out"
    out = gemm_kind(mode, "layers.2.linear_attn.out_proj", (5120, 6144), 128)
    assert {n for n in range(2, 131) if gemm_kernel_for_rows(out, n) == "ordered_bm32_bn32"} == set(range(49, 129))
    assert gemm_kind(mode, "linear_attn.out_proj", (5120, 6144), 64) == "bn32"
    assert gemm_kind(mode, "linear_attn.in_proj_qkv", (10240, 5120), 128) == "ordered_qkv_tiled"
    assert gemm_kind("ordered_prefill_qkv_tiled", "linear_attn.out_proj", (5120, 6144), 128) == "ordered_bn32"


def test_gate_up64_tiled_route():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    mode = "ordered_prefill_gate_up64"
    for role in ("mlp.gate_proj", "mlp.up_proj"):
        backend = gemm_kind(mode, role, (17408, 5120), 128)
        previous = gemm_kind("ordered_prefill_gdn_out", role, (17408, 5120), 128)
        for rows in range(2, 161):
            expected = "ordered_bm64_bn32" if 97 <= rows <= 128 else gemm_kernel_for_rows(previous, rows)
            assert gemm_kernel_for_rows(backend, rows) == expected
        assert gemm_kind(mode, role, (17408, 5120), 64) == "bn32"
        assert gemm_kind(mode, role, (5120, 17408), 128) == "bn32"
    assert gemm_kind(mode, "linear_attn.out_proj", (5120, 6144), 128) == "ordered_out_tiled"


def test_attention_qo_tiled_route():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    mode = "ordered_prefill_attention_qo"
    for role, shape in (("self_attn.q_proj", (12288, 5120)), ("self_attn.o_proj", (5120, 6144))):
        backend = gemm_kind(mode, f"layers.3.{role}", shape, 128)
        assert backend == "ordered_qo_tiled"
        assert gemm_kind(mode, role, shape, 64) == "bn32"
        assert gemm_kind(mode, role, shape[::-1], 128) == "bn32"
        assert gemm_kind("ordered_prefill_gate_up64", role, shape, 128) == "bn32"
        for rows in range(1, 193):
            expected = "bn32"
            if 49 <= rows <= 96:
                expected = "ordered_bm32_bn32"
            elif 97 <= rows <= 128:
                expected = "ordered_bm64_bn32"
            assert gemm_kernel_for_rows(backend, rows) == expected
    assert gemm_kind(mode, "self_attn.k_proj", (12288, 5120), 128) == "bn32"
    assert gemm_kind(mode, "mlp.gate_proj", (17408, 5120), 128) == "ordered_gate_up_tiled"


def test_gdn_ab_tiled_route():
    from mini_llm.ops.int4_linear import gemm_kind, gemm_kernel_for_rows

    mode = "ordered_prefill_gdn_ab"
    for role in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
        route = gemm_kind(mode, f"layers.0.{role}", (48, 5120), 128)
        assert route == "ordered_gdn_ab_tiled"
        assert gemm_kind(mode, role, (96, 5120), 128) == "bn32"
        assert gemm_kind(mode, role, (48, 5120), 64) == "bn32"
        assert gemm_kind("ordered_prefill_attention_qo", role, (48, 5120), 128) == "bn32"
        for rows in range(1, 193):
            assert gemm_kernel_for_rows(route, rows) == ("ordered_gdn_ab" if 2 <= rows <= 128 else "bn32")
    assert gemm_kind(mode, "self_attn.q_proj", (12288, 5120), 128) == "ordered_qo_tiled"
