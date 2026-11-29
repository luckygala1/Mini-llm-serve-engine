"""Recompute the fixed-schedule Decode A/B from raw request timestamps."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def summarize(model, baseline, probe):
    assert model["complete"] and model["candidate"] == {"down": "pairs1"}
    assert model["candidate_so_sha256"] == probe["candidate_so_sha256"]
    assert model["production_so_sha256"] == probe["production_so_sha256"]
    assert model["packed_lm_head"] and model["fused_gdn_ab_gates"]
    for key in ("model_sha256", "config_sha256", "prompts", "timed_output_boundary"):
        assert model[key] == baseline[key]
    assert model["loaded"] == baseline["loaded"]
    first, last = model["timed_output_boundary"]
    assert [first,last] == [33,240]
    assert set(model["cases"]) == {"repeat128", "wiki2048"}
    result = {}
    for name, case in model["cases"].items():
        expected = baseline["cases"][name]["trials"][0]["token_ids"]
        prefill = len(model["prompts"][name]) // 128
        diag = case["diagnostic"]
        assert diag["first_differing_token"] is None
        assert diag["logits_bitwise_equal"] == 39
        assert diag["candidate"]["candidate_calls"]["down"] >= 64
        assert diag["candidate"]["candidate_calls"]["down"] % 64 == 0
        assert diag["original"]["candidate_calls"] == {"gate_up":0,"down":0}
        assert diag["original"]["token_ids"] == diag["candidate"]["token_ids"] == expected[:40]
        assert len(diag["same_context_errors"]) == 39
        assert all(row["bitwise_equal"] and row["relative_l2"] == row["max_abs"] == 0
                   for row in diag["same_context_errors"])
        assert len(case["pairs"]) == 4
        values = []
        for pair in case["pairs"]:
            left, right = pair
            assert not left["candidate"] and right["candidate"]
            for arm in pair:
                counts = arm["graph"]
                assert (counts["captures"], counts["reuses"], counts["replays"], counts["eager_fallbacks"],
                        counts["discarded_tokens"]) == (0,1,255,prefill,0)
                assert arm["candidate_calls"] == {"gate_up":0,"down":0}
                assert arm["token_ids"] == expected and len(expected) == 256
                ts = arm["timestamps_ns"]
                assert len(ts) == len(expected) and ts == sorted(ts)
                measured = (ts[last-1]-ts[first-1]) / ((last-first)*1e6)
                assert isfinite(measured) and isclose(measured, arm["tpot_ms"])
            values.append([left["tpot_ms"], right["tpot_ms"]])
        drops = [100 * (1 - b/a) for a,b in values]
        medians = [median(row[i] for row in values) for i in (0,1)]
        assert isclose(median(drops), case["tpot"]["paired_drop_pct"])
        result[name] = dict(individual_pairs_ms=values, baseline_tpot_ms=medians[0],
                            candidate_tpot_ms=medians[1], paired_median_drop_pct=median(drops),
                            wins=sum(v>0 for v in drops), drops_pct=drops,
                            measured_candidate_tokens_per_s=1000/medians[1],
                            bitwise_equal_logits=39,
                            captured_host_down_dispatches=diag["candidate"]["candidate_calls"]["down"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","baseline","probe"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(read(args.model),read(args.baseline),read(args.probe)),
                      indent=2,allow_nan=False))
