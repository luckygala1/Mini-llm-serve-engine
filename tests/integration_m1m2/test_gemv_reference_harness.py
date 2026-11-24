"""CPU checks for experiment contracts; these do not validate a GPU kernel."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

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
        "tokenrush_triton": lambda *unused: torch.full((n,), 32.0, dtype=torch.bfloat16),
    }
    checks = check_outputs(torch, functions, inputs, "bf16")
    assert checks["passed"]
    assert checks["all_row_comparisons"]["tokenrush_triton_vs_warp_reduce"]["max_abs_error"] == 0
    functions["tokenrush_triton"] = lambda *unused: torch.full((n,), 33.0, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        check_outputs(torch, functions, inputs, "bf16")
    functions["tokenrush_triton"] = native
    with pytest.raises(RuntimeError, match="output contract"):
        check_outputs(torch, functions, inputs, "bf16")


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
