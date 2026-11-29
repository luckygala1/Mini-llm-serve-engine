"""Compare each candidate's reduction arithmetic with an independent CPU oracle."""

from hashlib import sha256
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from exact_prepare import _ordered_mean, _square_qk


@triton.jit
def _probe_mean(Y, MEANS):
    head = tl.program_id(0)
    query = head < 24
    row = tl.where(query, head * 512, 12288 + (head - 24) * 256)
    tl.store(MEANS + head, _ordered_mean(Y + row, query))


def component_sum(vectors):
    result = vectors[..., 0]
    for component in range(1, 4):
        result = result + vectors[..., component]
    return result


def halving_sum(lanes):
    while lanes.shape[-1] > 1:
        lower, upper = lanes.chunk(2, dim=-1)
        lanes = lower + upper
    return lanes[:, 0] / 256


def mean_by_launch(rows, lane_count):
    # The observed ATen launches have 32 Q lanes or 64 K lanes and use vec4
    # loads. The two launches pair their vectors at different stages.
    first, second = rows.view(-1, 2, 32, 4).unbind(1)
    lanes = (component_sum(first + second) if lane_count == 32
             else component_sum(first) + component_sum(second))
    return halving_sum(lanes)


def count_different(a, b):
    assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape
    return int((a.view(torch.int32) != b.view(torch.int32)).count_nonzero())


def case(values):
    # Triton 3.7.1's interpreter truncates an unannotated narrowing cast. Use
    # BF16-exact inputs to isolate the actual FP32 square and reduction tree.
    y = values.bfloat16().float()
    qpack, k, _ = y.split((12288, 1024, 1024))
    q = qpack.view(24, 512)[:, :256]
    square_q, square_k = q.square(), k.view(4, 256).square()
    means_q, means_k = mean_by_launch(square_q, 32), mean_by_launch(square_k, 64)
    actual = torch.empty(28, dtype=torch.float32)
    _probe_mean[(28,)](y, actual, num_warps=1)
    squared = (torch.empty_like(square_q, memory_format=torch.contiguous_format),
               torch.empty_like(square_k))
    _square_qk[(28,)](y, *squared, num_warps=4)
    return dict(
        mean_diffs={"q": count_different(means_q, actual[:24]),
                    "k": count_different(means_k, actual[24:])},
        square_diffs={"q": count_different(square_q, squared[0]),
                      "k": count_different(square_k, squared[1])},
        wrong_tree_diffs={"q": count_different(means_q, mean_by_launch(square_q, 64)),
                          "k": count_different(means_k, mean_by_launch(square_k, 32))},
    )


def run():
    assert triton.knobs.runtime.interpret and not torch.cuda.is_available()
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(509302)
    controls = torch.arange(14336)
    inputs = {
        "random": torch.randn(14336, generator=generator),
        "dynamic_range": torch.randn(14336, generator=generator) * torch.exp2((controls % 19 - 9).float()),
        "mixed_magnitude": torch.randn(14336, generator=generator) * torch.where(controls % 4 == 0, 16, 0.015625),
        "zero_rows": torch.randn(14336, generator=generator),
    }
    inputs["zero_rows"][:256].zero_()
    inputs["zero_rows"][12288:12544].zero_()
    cases = {label: case(row) for label, row in inputs.items()}
    assert all(not any(result[key].values()) for result in cases.values()
               for key in ("mean_diffs", "square_diffs"))
    assert all(sum(result["wrong_tree_diffs"][kind] for result in cases.values()) > 0 for kind in ("q", "k"))
    source = Path(__file__).with_name("exact_prepare.py")
    print(json.dumps(dict(torch=str(torch.__version__), triton=triton.__version__,
                          source_sha256=sha256(source.read_bytes()).hexdigest(), device="cpu",
                          input_kind="bf16_exact_fp32", checked_means=28 * len(cases),
                          checked_squares=28 * 256 * len(cases), cases=cases), indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
