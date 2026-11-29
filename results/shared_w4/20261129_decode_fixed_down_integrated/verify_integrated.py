"""Verify the integrated Down route, fixed inputs and unprofiled token timestamps."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def check(mini, baseline, trace, nodes):
    assert mini["complete"] and mini["split_attention_v"] and mini["head"]["packed"]
    for field in ("model_sha256", "config_sha256", "timed_output_boundary", "prompts", "kv_dtype", "loaded"):
        assert mini[field] == baseline[field]
    assert mini["timed_output_boundary"] == [33, 240]
    cases = {}
    for name, n in (("repeat128",128), ("wiki2048",2048)):
        case = mini["cases"][name]
        expected = baseline["cases"][name]["trials"][0]["token_ids"]
        assert len(case["trials"]) == 3 and len(expected) == 256
        for row in case["trials"]:
            assert row["token_ids"] == expected
            g = row["graph"]
            assert (g["captures"],g["reuses"],g["replays"],g["eager_fallbacks"],g["discarded_tokens"]) == (
                0,1,255,n//128,0,
            )
            marks = row["timestamps_ns"]
            assert len(marks) == 256 and all(a < b for a,b in zip(marks,marks[1:]))
            assert isclose(row["tpot_ms"], (marks[239]-marks[32])/207e6)
        samples = [row["tpot_ms"] for row in case["trials"]]
        cases[name] = dict(tpot_ms_all=samples, median_tpot_ms=median(samples),
                           median_tok_per_s=1000/median(samples))
    assert trace["complete"] and trace["profile"] and trace["split_attention_v"]
    assert trace["model_sha256"] == mini["model_sha256"]
    assert trace["prompts"]["wiki2048"] == mini["prompts"]["wiki2048"]
    assert trace["cases"]["wiki2048"]["trials"][0]["token_ids"] == mini["cases"]["wiki2048"]["trials"][0]["token_ids"]
    fixes = [g for g in nodes["groups"] if g["symbol"] == "int4_down_fixed_pairs"]
    assert nodes["replays"] == 32 and len(fixes) == 1 and fixes[0]["count"] == 64
    assert fixes[0]["grid"] == [5120,1,1] and fixes[0]["block"] == [128,1,1]
    return dict(cases=cases, fixed_kernel_per_replay=fixes[0]["count"],
                fixed_kernel_mean_ms=fixes[0]["mean_ms"], replays=nodes["replays"],
                kernels_per_replay=nodes["kernels_per_replay"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("mini","baseline","trace","nodes"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(read(a.mini),read(a.baseline),read(a.trace),read(a.nodes)),
                      indent=2,allow_nan=False))
