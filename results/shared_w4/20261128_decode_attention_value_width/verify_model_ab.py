"""Verify the whole-model V-split result and reproduce the matched TPOT summary."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

CONTEXTS = ("wiki2048", "wiki_row0_0", "wiki_row2_1024")
TIMED = (33, 240)


def read(path):
    return json.loads(path.read_text())


def check_graph(row, count, diagnostic):
    stats = row["graph"]
    assert (stats["captures"], stats["reuses"], stats["replays"], stats["eager_fallbacks"]) == (
        int(diagnostic), int(not diagnostic), count - 1, 16,
    )
    stamps = row["timestamps_ns"]
    assert len(row["token_ids"]) == len(stamps) == count
    assert stamps == sorted(stamps) and all(value > 0 for value in stamps)
    assert stats["discarded_tokens"] == 0


def verify(result, reference, inputs):
    assert result["complete"] and result["candidate"] == "value_splits4"
    assert result["fused_gdn_ab_gates"] and result["packed_lm_head"]
    for key in ("model_sha256", "config_sha256"):
        assert result[key] == reference[key] == inputs[key]
    assert result["timed_output_boundary"] == reference["timed_output_boundary"] == list(TIMED)
    assert result["loaded"] == reference["loaded"]
    assert result["prompts"] == {"wiki2048": reference["prompts"]["wiki2048"], **inputs["prompts"]}
    report = {"verified": False, "logits": {}, "long_fixed": None}
    cases = result["cases"]
    for name, case in cases.items():
        assert name in CONTEXTS
        count = 256 if name == "wiki2048" else 128
        diag = case["diagnostic"]
        a, b = (diag[k] for k in ("original", "candidate"))
        assert not a["candidate"] and b["candidate"]
        for row in (a,b):
            check_graph(row, count, True)
        first_diff = next((i for i,(x,y) in enumerate(zip(a["token_ids"], b["token_ids"], strict=True),1) if x != y), None)
        assert first_diff == diag["first_differing_token"]
        samples = diag["same_context_errors"]
        if first_diff is None:
            assert len(samples) == count-1
        equal = sum(x["bitwise_equal"] for x in samples)
        assert equal == diag["logits_bitwise_equal"]
        assert all(isfinite(row["max_abs"]) and isfinite(row["relative_l2"]) for row in samples)
        assert all(row["max_abs"] == 0 for row in samples if row["bitwise_equal"])
        report["logits"][name] = {
            "token_count": count,
            "first_differing_token": first_diff,
            "equal_logit_rows": equal,
            "compared_logit_rows": len(samples),
        }
        if first_diff is not None or equal != count-1:
            return report
        if name != "wiki2048":
            assert not case["pairs"]
            continue
        expected = reference["cases"][name]["trials"][0]["token_ids"]
        assert a["token_ids"] == b["token_ids"] == expected
        pairs = case["pairs"]
        assert len(pairs) == 4
        values = []
        first, last = TIMED
        for left, right in pairs:
            assert not left["candidate"] and right["candidate"]
            for arm in (left, right):
                check_graph(arm, count, False)
                assert arm["token_ids"] == expected
                marks = arm["timestamps_ns"]
                tpot = (marks[last-1] - marks[first-1])/((last-first)*1e6)
                assert isclose(tpot, arm["tpot_ms"])
            values.append([left["tpot_ms"], right["tpot_ms"]])
        old, new = (median(v[k] for v in values) for k in (0,1))
        drops = [100*(1-b/a) for a,b in values]
        assert isclose(case["tpot"]["paired_drop_pct"], median(drops))
        report["long_fixed"] = dict(baseline_tpot_ms=old, candidate_tpot_ms=new,
                                    candidate_tokens_per_s=1000/new, paired_delta_pct=median(drops),
                                    faster_pairs=sum(d>0 for d in drops), individual_pairs_ms=values)
    assert set(cases) == set(CONTEXTS)
    assert report["long_fixed"] is not None
    report["verified"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "reference", "heldout_inputs"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(read(args.result), read(args.reference), read(args.heldout_inputs)),
                     indent=2, allow_nan=False))
