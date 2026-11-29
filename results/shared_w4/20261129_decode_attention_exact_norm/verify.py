"""Independently validate the probe, model pairs, and trace evidence."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median


def load_checks():
    path = Path(__file__).resolve().parents[1] / "20261129_decode_gdn_ab_stream/verify_model.py"
    spec = spec_from_file_location("decode_requests", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_request


def read(path):
    return json.loads(path.read_text())


def summarize_probe(probe):
    assert "RTX 5090" in probe["gpu"]
    assert probe["banks"] == 16 and probe["rotary_dim"] == 64
    fields = probe["tested_fields"]
    assert fields == ["q", "k", "v", "gate", "inverse_rms"]
    assert set(probe["checks"]) == {"ordered", "native_mean"}
    result = {}
    for mode, steps in probe["checks"].items():
        assert len(steps) == 24
        assert all(set(step) == {"timed", "diagnostic"} for step in steps)
        assert all(set(step["timed"]) == set(fields[:-1]) and set(step["diagnostic"]) == set(fields)
                   for step in steps)
        comparison = {
            field: {key: sum(step[group].get(field, {}).get(key, 0)
                             for step in steps for group in ("timed", "diagnostic"))
                    for key in ("different", "nonfinite")}
            for field in fields
        }
        assert all(min(row.values()) >= 0 for row in comparison.values())
        result[mode] = {"comparison": comparison}
        if any(any(row.values()) for row in comparison.values()):
            assert mode not in probe["timings"] and mode not in probe["eligible"]
            continue
        timing = probe["timings"][mode]
        a, b = (timing["samples_us"][key] for key in ("control", mode))
        assert len(a) == len(b) == 10 and min(a + b) > 0
        drops = [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]
        assert drops == timing["paired_drops_pct"]
        assert median(drops) == timing["paired_drop_pct"]
        wins = sum(d > 0 for d in drops)
        assert wins == timing["wins"]
        assert (mode in probe["eligible"]) == (wins >= 8 and median(drops) > 0)
        result[mode].update(median_us={"control": median(a), mode: median(b)},
                            paired_median_drop_pct=median(drops), wins=wins)
    return result


def summarize_model(model, base, eligible, *, profile):
    assert model["complete"] and model["profile"] == profile
    keys = ("model_sha256", "config_sha256", "loaded", "timed_output_boundary")
    assert all(model[key] == base[key] for key in keys) and model["timed_output_boundary"] == [33, 240]
    assert set(model["trials"]).issubset(eligible)
    check_request = load_checks()
    result = {}
    qualified = []
    for mode, cases in model["trials"].items():
        assert set(cases) == ({"repeat128"} if profile else set(base["prompts"]))
        summaries = {}
        for name, case in cases.items():
            ids = base["prompts"][name]
            expected = base["cases"][name]["trials"][0]["token_ids"]
            prefill = ceil(len(ids) / 128)
            assert case["input_ids"] == ids and case["dispatch_counts"] == {"warmup": 32, "capture": 16}
            check_request(case["control"], expected, prefill, seed=True)
            candidate_tokens = case["candidate"]["token_ids"]
            check_request(case["candidate"], candidate_tokens, prefill, seed=True)
            first = next((i for i, (a, b) in enumerate(zip(candidate_tokens, expected, strict=True), 1)
                          if a != b), None)
            assert first == case["first_differing_output"]
            rows = case["logits"]
            assert len(rows) == (255 if first is None else first - 1)
            exact = sum(row["mismatches"] == 0 for row in rows)
            assert case["bitwise_logits"] == exact
            assert all(row["max_abs"] == row["relative_l2"] == 0 for row in rows if row["mismatches"] == 0)
            passed = exact == 255 and first is None
            summaries[name] = {"bitwise_logits": exact, "first_differing_output": first}
            assert case["numeric_gate"] == passed
            if not passed:
                assert not case["pairs"]
                continue
            if profile:
                assert not case["pairs"] and set(case["profiles"]) == {"control", "candidate"}
                for row in case["profiles"].values():
                    check_request(row, expected, prefill, seed=False)
                summaries[name]["qualified"] = True
                continue
            assert len(case["pairs"]) == 6
            samples = {arm: [] for arm in ("control", "candidate")}
            for pair in case["pairs"]:
                assert set(pair) == set(samples)
                for arm, row in pair.items():
                    tpot = check_request(row, expected, prefill, seed=False)
                    assert isclose(tpot, row["tpot_ms"], rel_tol=1e-12)
                    samples[arm].append(tpot)
            drops = [100.0 * (1.0 - b / a) for a, b in zip(*samples.values(), strict=True)]
            assert all(isclose(a, b, abs_tol=1e-10)
                       for a, b in zip(drops, case["paired_drops_pct"], strict=True))
            wins = sum(d > 0 for d in drops)
            assert wins == case["wins"]
            drop = median(drops)
            summaries[name].update(median_tpot_ms={k: median(v) for k, v in samples.items()},
                                   paired_drops_pct=drops, paired_median_drop_pct=drop,
                                   wins=wins, qualified=wins >= 5 and drop > 0)
        if all(row.get("qualified") for row in summaries.values()):
            qualified.append(mode)
        result[mode] = summaries
    assert len(qualified) <= 1 and model["selected_mode"] == next(iter(qualified), None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "probe"):
        parser.add_argument(name, type=Path)
    for name in ("model", "profile", "graph"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    base, probe = read(args.baseline), read(args.probe)
    out = {"micro": summarize_probe(probe), "eligible": probe["eligible"]}
    if args.model:
        model = read(args.model)
        out["model"] = summarize_model(model, base, probe["eligible"], profile=False)
        out["selected_mode"] = model["selected_mode"]
    if args.profile or args.graph:
        assert args.model and args.profile and args.graph and model["selected_mode"]
        profile, graph = read(args.profile), read(args.graph)
        summarize_model(profile, base, [model["selected_mode"]], profile=True)
        assert set(graph) == {"control", "candidate"} and all(row["replays"] == 32 for row in graph.values())
        assert graph["control"]["counts"]["prep_nodes"] == 192
        assert graph["candidate"]["counts"]["prep_nodes"] == (16 if model["selected_mode"] == "ordered" else 64)
        out["graph"] = {arm: {k: v for k, v in row.items() if k != "steps"} for arm, row in graph.items()}
    print(json.dumps(out, indent=2, allow_nan=False))
