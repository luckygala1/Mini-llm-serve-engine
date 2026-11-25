"""CPU checks for experiment contracts; these do not validate a GPU kernel."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

import benchmark_int4_gemv as benchmark
from benchmark_int4_gemv import check_outputs, cuda_callable, parse_args
from reference_backends.tokenrush import validate_inputs, verify_source


def test_cli_preserves_old_measurement_and_names_reference_contract(tmp_path):
    output = str(tmp_path / "result.json")
    old = parse_args(["--backend", "both", "--output", output])
    assert (old.backend_names, old.output_contract, old.weight_copies, old.graph_calls) == (
        ["baseline", "warp_reduce"], "fp32", 4, 32,
    )
    reference = parse_args(["--backend", "reference", "--output", output])
    assert (reference.backend_names, reference.output_contract,
            reference.weight_copies, reference.graph_calls) == (
        ["warp_reduce", "tokenrush_triton"], "bf16", 9, 36,
    )
    split = parse_args(["--backend", "reference_splitk", "--output", output])
    assert split.backend_names == ["warp_reduce", "tokenrush_splitk4"]
    old_all = parse_args(["--backend", "all", "--output", output])
    assert old_all.backend_names == ["baseline", "warp_reduce", "tokenrush_triton"]
    group128 = parse_args(["--backend", "group128_ab", "--output", output])
    assert (group128.backend_names, group128.output_contract,
            group128.weight_copies, group128.graph_calls) == (
        ["warp_reduce", "group128"], "fp32", 9, 36,
    )
    group128_reference = parse_args(["--backend", "group128_reference", "--output", output])
    assert (group128_reference.backend_names, group128_reference.output_contract,
            group128_reference.weight_copies, group128_reference.graph_calls) == (
        ["warp_reduce", "group128", "tokenrush_triton"], "bf16", 9, 36,
    )
    group128_profile = parse_args([
        "--backend", "group128", "--mode", "profile", "--case", "down", "--output", output,
    ])
    assert group128_profile.backend_names == ["group128"]
    with pytest.raises(SystemExit):
        parse_args(["--backend", "reference", "--output-contract", "fp32", "--output", output])
    with pytest.raises(SystemExit):
        parse_args(["--backend", "tokenrush_triton", "--mode", "profile", "--case", "down",
                    "--output", output])


def test_bf16_gate_uses_named_backends_and_catches_wrong_values():
    # Low nibble=1 -> weight 0; high nibble=2 -> weight 0.5. With x=1,
    # every row is exactly 64 * 0.5 = 32, independently of the harness math.
    n, k = 9, 128
    q = torch.full((n, k // 2), 0x21, dtype=torch.uint8)
    scale = torch.full((n, 1), 0.5, dtype=torch.bfloat16)
    minimum = torch.full((n, 1), -0.5, dtype=torch.bfloat16)
    x = torch.ones(k, dtype=torch.bfloat16)
    inputs = q, scale, minimum, x, 128

    def native(*unused):
        return torch.full((n,), 32.0, dtype=torch.float32)

    functions = {
        "warp_reduce": cuda_callable(torch, native, "bf16"),
        "group128": cuda_callable(torch, native, "bf16"),
        "tokenrush_triton": lambda *unused: torch.full((n,), 32.0, dtype=torch.bfloat16),
    }
    checks = check_outputs(torch, functions, inputs, "bf16")
    assert checks["passed"]
    assert checks["all_row_comparisons"]["group128_vs_warp_reduce"]["max_abs_error"] == 0
    assert checks["all_row_comparisons"]["tokenrush_triton_vs_warp_reduce"]["max_abs_error"] == 0
    functions["tokenrush_triton"] = lambda *unused: torch.full((n,), 33.0, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        check_outputs(torch, functions, inputs, "bf16")
    functions["tokenrush_triton"] = native
    with pytest.raises(RuntimeError, match="output contract"):
        check_outputs(torch, functions, inputs, "bf16")


def test_group128_report_names_preserve_historical_aliases(tmp_path, monkeypatch):
    # Exercise reporting with CPU arithmetic and fixed fake timings. These
    # timings are test inputs only, not a GPU performance measurement.
    n, k = 9, 128
    inputs = (
        torch.full((n, k // 2), 0x21, dtype=torch.uint8),
        torch.full((n, 1), 0.5, dtype=torch.bfloat16),
        torch.full((n, 1), -0.5, dtype=torch.bfloat16),
        torch.ones(k, dtype=torch.bfloat16),
        128,
    )
    monkeypatch.setattr(benchmark, "CASES", {"gate_up": (n, k)})
    monkeypatch.setattr(benchmark, "make_inputs", lambda *args: [inputs] * args[-1])
    monkeypatch.setattr(benchmark, "capture", lambda _torch, fn, _copies, _args: (fn, None))

    for backend in ("both", "group128_ab", "group128_reference", "group128_sweep"):
        args = parse_args(["--backend", backend, "--output", str(tmp_path / f"{backend}.json")])
        functions = {
            name: cuda_callable(torch, lambda *unused: torch.full((n,), 32.0), args.output_contract)
            for name in args.backend_names
        }
        fake_times = {fn: float(12 - index * 2) for index, fn in enumerate(functions.values())}
        monkeypatch.setattr(benchmark, "measure", lambda _torch, fn, _args: fake_times[fn])
        result = benchmark.run_case(torch, "gate_up", functions, args)
        if backend == "group128_sweep":
            assert args.backend_names == ["warp_reduce", "group128_w4", "group128_w8", "group128_w16"]
            assert (args.weight_copies, args.graph_calls, args.replays, args.pairs) == (9, 36, 8, 5)
            assert [t["backend"] for t in result["trials"] if t["order_index"] == 0] == [
                *args.backend_names, "warp_reduce"]
            assert len(result["trials"]) == 20
        expected_pairs = {f"{args.backend_names[0]}_over_{name}" for name in args.backend_names[1:]}
        assert set(result["paired_comparisons"]) == expected_pairs
        for name in args.backend_names[1:]:
            pair = result["paired_comparisons"][f"{args.backend_names[0]}_over_{name}"]
            assert pair["numerator_backend"] == args.backend_names[0]
            assert pair["denominator_backend"] == name
            assert pair["median_ratio"] == fake_times[functions[args.backend_names[0]]] / fake_times[functions[name]]
        if backend == "both":
            assert result["median_paired_ratio"] == 1.2
            assert result["paired_baseline_over_candidate_ratios"] == [1.2] * args.pairs
            assert result["correctness"]["candidate_vs_baseline_all_rows"]["max_abs_error"] == 0
        else:
            assert "median_paired_ratio" not in result
            assert "paired_baseline_over_candidate_ratios" not in result
            assert "candidate_vs_baseline_all_rows" not in result["correctness"]


def test_upstream_k_boundary_and_source_drift_are_rejected(tmp_path):
    # Upstream has no K mask: reject the old short-K test before touching CUDA.
    q = torch.zeros((1, 64), dtype=torch.uint8)
    scale = torch.ones((1, 1), dtype=torch.bfloat16)
    minimum = torch.zeros_like(scale)
    x = torch.ones(128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 1024"):
        validate_inputs(q, scale, minimum, x, 128)
    with pytest.raises(ValueError, match="group_size=128"):
        validate_inputs(q, scale, minimum, x, 64)
    changed = tmp_path / "quant.py"
    changed.write_text("# not the pinned Token Rush source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_source(changed)
