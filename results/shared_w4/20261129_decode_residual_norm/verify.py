"""Recalculate the pinned probe, full-model pair and ordinary CLI evidence."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median


SHARED = Path(__file__).resolve().parent.parent


def module(path, name):
    spec = spec_from_file_location(name, SHARED / path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read(path):
    return json.loads(path.read_text())


def verify(base, probe, model, profile, graph):
    assert model["complete"] and profile["complete"] and not model["profile"] and profile["profile"]
    assert model["selected_mode"] == profile["selected_mode"] == "residual_norm"
    assert probe["exact"] and probe["banks"] == 128
    for key in ("model_sha256", "config_sha256", "loaded", "timed_output_boundary"):
        assert model[key] == profile[key] == base[key]
    assert model["timed_output_boundary"] == [33, 240]
    pair = probe
    assert len(pair["paired_drops_pct"]) == pair["wins"] == 10
    assert len(probe["checks"]) == 14
    assert all(not any(row["different"] + row["nonfinite"]) for row in probe["checks"])

    checks = module("20261129_decode_gdn_ab_stream/verify_model.py", "decode_request_checks")
    summaries = {}
    for report in (model, profile):
        cases = report["trials"]["residual_norm"]
        assert set(cases) == ({"repeat128"} if report["profile"] else set(base["prompts"]))
        for name, case in cases.items():
            ids = base["prompts"][name]
            expected = base["cases"][name]["trials"][0]["token_ids"]
            prefill = ceil(len(ids) / 128)
            assert case["input_ids"] == ids and case["dispatch_counts"] == {"warmup": 256, "capture": 128}
            assert case["numeric_gate"] and case["bitwise_logits"] == len(case["logits"]) == 255
            assert case["first_differing_output"] is None
            assert all(row["mismatches"] == row["max_abs"] == row["relative_l2"] == 0
                       for row in case["logits"])
            for arm in ("control", "candidate"):
                checks.check_request(case[arm], expected, prefill, seed=True)
            if report["profile"]:
                assert len(case["pairs"]) == 0
                for row in case["profiles"].values():
                    checks.check_request(row, expected, prefill, seed=False)
                continue
            assert len(case["pairs"]) == 6
            samples = [dict((arm, checks.check_request(row, expected, prefill, seed=False))
                            for arm, row in pair.items()) for pair in case["pairs"]]
            drops = [100 * (1 - s["candidate"] / s["control"]) for s in samples]
            assert case["wins"] == sum(d > 0 for d in drops)
            assert all(isclose(a, b, abs_tol=1e-10) for a, b in zip(drops, case["paired_drops_pct"]))
            summaries[name] = dict(medians_ms={arm: median(s[arm] for s in samples) for arm in samples[0]},
                                   paired_drops_pct=drops, paired_median_drop_pct=median(drops),
                                   wins=case["wins"])
    assert all(x["replays"] == 32 for x in graph.values())
    assert graph["control"]["counts"]["unfused_chains"] == [128]
    assert graph["candidate"]["counts"]["fused_nodes"] == [128]
    return dict(micro=dict(median_us=probe["median_us"], paired_drop_pct=probe["paired_drop_pct"], wins=probe["wins"]), model=summaries,
                graph={k: dict(counts=x["counts"], times_ms=x["times_ms"]) for k, x in graph.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "probe", "model", "profile", "graph"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--mini", type=Path)
    args = parser.parse_args()
    base, probe, model, profile, graph = [read(p) for p in (args.baseline, args.probe, args.model, args.profile, args.graph)]
    report = verify(base, probe, model, profile, graph)
    if args.cli or args.mini:
        assert args.cli and args.mini
        cli, mini = read(args.cli), read(args.mini)
        assert cli["fused_attention_decode_prepare"] == 16 and mini["fused_attention_decode_prepare"]
        assert cli["fused_decode_residual_norm"] and mini["fused_decode_residual_norm"]
        integrated = module("20261129_decode_gdn_conv_pack/verify_integrated.py", "check_cli")
        report["integrated"] = integrated.verify(base, cli, mini)
    print(json.dumps(report, indent=2, allow_nan=False))
