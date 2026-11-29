"""Recompute the Gate/Up bandwidth comparison from archived GPU traces."""

import json
from pathlib import Path


SHARED = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads((SHARED / path).read_text())


def one(items, condition):
    matches = [item for item in items if condition(item)]
    if len(matches) != 1:
        raise ValueError(f"Expected one result, found {len(matches)}")
    return matches[0]


def main():
    k8 = "20261129_decode_paged_k8_integrated"
    nodes = read(f"{k8}/nodes.json")
    formal = read(f"{k8}/comparison.json")
    profile = read(f"{k8}/profile.json")
    stream = read("20261128_decode_gateup_read/stream_read.json")
    assert profile["gpu"] == stream["gpu"] == "NVIDIA GeForce RTX 5090"
    assert profile["model_sha256"] == formal["model_sha256"]
    assert profile["profile"] and profile["complete"] and nodes["replays"] == 32

    peak_case = max(stream["cases"], key=lambda key: stream["cases"][key]["logical_read_gb_s"])
    reference = stream["cases"][peak_case]["logical_read_gb_s"]
    external = {}
    for key, case in formal["cases"].items():
        mini = case["mini"]["median_tpot_ms"]
        sglang = case["sglang"]["median_tpot_ms"]
        external[key] = dict(mini_tpot_ms=mini, sglang_tpot_ms=sglang,
                             mini_minus_sglang_ms=mini - sglang,
                             sglang_output_first_difference_by_trial=case["sglang"]["per_trial_first_difference_vs_mini"])
    long_gap = external["wiki2048"]["mini_minus_sglang_ms"]
    kernels = {}
    for name, rows, columns, symbol, launches, blocks in (
        ("gate_up", 34816, 5120, "int4_gemv_symmetric_rowpair_kernel", 64, 17408),
        ("down", 5120, 17408, "int4_down_fixed_pairs", 64, 5120),
        ("gdn_qkv_z", 16384, 5120, "int4_gemv_symmetric_rowpair_kernel", 48, 8192),
    ):
        group = one(nodes["groups"], lambda group: group["symbol"] == symbol and
                    group["count"] == launches and group["grid"] == [blocks, 1, 1])
        logical_bytes = launches * rows * (columns // 2 + 2 * (columns // 128))
        at_reference_ms = logical_bytes / (reference * 1e6)
        kernels[name] = dict(shape=[rows, columns], measured_gpu_ms=group["mean_ms"],
                             measured_launches=launches, logical_weight_and_scale_bytes=logical_bytes,
                             logical_gb_s=logical_bytes / (group["mean_ms"] * 1e6),
                             extrapolated_ms_at_stream_reference=at_reference_ms,
                             extrapolated_headroom_ms=group["mean_ms"] - at_reference_ms)

    return dict(checkpoint_sha256=formal["model_sha256"], gpu=profile["gpu"],
                graph_replays=nodes["replays"], stream_reference_workload=peak_case,
                stream_reference_logical_gb_s=reference, kernels=kernels,
                same_batch_steady_decode=external,
                gate_up_reduction_pct_needed_to_cover_2048_gap_if_fully_additive=
                100 * long_gap / kernels["gate_up"]["measured_gpu_ms"])


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
