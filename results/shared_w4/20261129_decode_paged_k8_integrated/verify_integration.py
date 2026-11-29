"""Check the standard paged-K8 route, request correctness, and GPU kernels."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


def read(path):
    return json.loads(path.read_text())


def serving(cli, mini, baseline):
    assert cli["paged_k8_decode"] and cli["paged_k8"] and not cli["split_value_decode"]
    assert cli["loaded"] == mini["loaded"] == baseline["loaded"]
    assert cli["prompt_ids"] == baseline["prompts"]["wiki2048"]
    for key in ("model_sha256", "config_sha256", "corpus_sha256"):
        assert cli[key] == mini[key] == baseline[key]
    expected = baseline["cases"]["wiki2048"]["trials"][0]["token_ids"][:20]
    assert len(cli["trials"]) == 6
    for i, item in enumerate(cli["trials"]):
        assert item["token_ids"] == expected and item["graph"]["replays"] == 19
        assert item["graph"]["captures"] == int(i == 0)
        assert item["graph"]["reuses"] == int(i != 0)
    assert cli["graph_seed"]["token_ids"] == expected
    assert cli["graph_seed"]["graph"]["captures"] == 1
    assert mini["complete"] and not mini["profile"] and mini["attention"] == "paged_k8_sm120"
    assert mini["prompts"] == baseline["prompts"]
    assert mini["timed_output_boundary"] == baseline["timed_output_boundary"] == [33, 240]
    summary = {}
    for name, case in mini["cases"].items():
        target = baseline["cases"][name]["trials"][0]["token_ids"]
        assert len(case["trials"]) == 3 and len(target) == 256
        periods = []
        for row in case["trials"]:
            assert row["token_ids"] == target
            graph = row["graph"]
            assert (graph["captures"], graph["reuses"], graph["replays"], graph["discarded_tokens"]) == (0, 1, 255, 0)
            stamps = row["timestamps_ns"]
            assert len(stamps) == 256 and all(b > a for a, b in zip(stamps, stamps[1:]))
            value = (stamps[239] - stamps[32]) / 207e6
            assert math.isclose(value, row["tpot_ms"])
            periods.append(value)
        summary[name] = dict(median_tpot_ms=median(periods), tpot_ms_all=periods,
                             median_tok_per_s=1000 / median(periods))
    return summary


def graph_kernels(profile, nodes, baseline):
    assert profile["complete"] and profile["profile"] and profile["attention"] == "paged_k8_sm120"
    assert len(profile["cases"]["wiki2048"]["trials"]) == 1
    assert profile["cases"]["wiki2048"]["trials"][0]["token_ids"] == baseline["cases"]["wiki2048"]["trials"][0]["token_ids"]
    assert nodes["replays"] == 32
    totals = {}
    for expected in ("qk_k8", "pv_k8", "prepare_probs", "merge_tiles", "int4_down_fixed_pairs"):
        matched = [r for r in nodes["groups"] if re.search(r"\b"+expected+r"\b", r["symbol"])]
        assert sum(row["count"] for row in matched) == (64 if expected == "int4_down_fixed_pairs" else 16), expected
        assert all(len(row["ms_by_replay"]) == 32 for row in matched)
        totals[expected] = sum(row["mean_ms"] for row in matched)
    assert all("fmha_cutlassF" not in row["symbol"] for row in nodes["groups"])
    assert all(row["symbol"] != "gather_kv" for row in nodes["groups"])
    return dict(attention_ms=sum(totals[name] for name in ("qk_k8", "pv_k8", "prepare_probs", "merge_tiles")),
                replays=nodes["replays"], nodes_per_replay=nodes["kernels_per_replay"],
                kernel_span_median_ms=nodes["gpu_kernel_span_median_ms"],
                busy_union_median_ms=nodes["gpu_busy_union_median_ms"],
                internal_gap_median_ms=nodes["gpu_internal_gap_median_ms"], kernels=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cli", "mini", "baseline", "profile", "nodes"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    baseline = read(args.baseline)
    print(json.dumps(dict(cases=serving(read(args.cli), read(args.mini), baseline),
                          graph=graph_kernels(read(args.profile), read(args.nodes), baseline)),
                     indent=2, allow_nan=False))
