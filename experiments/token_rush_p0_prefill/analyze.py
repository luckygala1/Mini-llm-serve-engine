"""Recompute paired latency, peak memory and teacher-forced error from JSON."""

import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median


def analyze(report):
    assert report["complete"] and report["micro"]["qualified"]
    output_count = report["output_tokens"]
    by_corpus = defaultdict(list)
    cases = []
    for case in report["cases"]:
        rows = case["teacher"]
        assert len(rows) == output_count and all(isfinite(value) for row in rows for value in row.values())
        by_corpus[case["corpus"]].extend(rows)
        samples = defaultdict(list)
        generated_first_differences = []
        assert len(case["pairs"]) == 6
        for i, pair in enumerate(case["pairs"]):
            assert list(pair) == (["control", "candidate"] if i % 2 == 0 else ["candidate", "control"])
            assert pair["control"]["tensor_core_calls"] == 0
            a, b = (pair[n]["token_ids"] for n in ("control","candidate"))
            generated_first_differences.append(next((j for j,(x,y) in enumerate(zip(a,b,strict=True),1)
                                                      if x != y),None))
            for arm,row in pair.items():
                t = row["timestamps_ns"]
                assert len(t)==len(row["token_ids"])==output_count
                assert all(a < b for a,b in zip(t,t[1:]))
                assert row["graph"]["replays"] == output_count-1
                for metric,value in (("ttft_ms",t[0]/1e6),("e2e_ms",t[-1]/1e6),
                                     ("tpot_ms",(t[-1]-t[1])/(output_count-2)/1e6)):
                    assert isclose(row[metric], value, rel_tol=1e-10)
                    samples[metric,arm].append(value)
                for metric in ("peak_allocated_bytes", "peak_reserved_bytes", "materialized_bf16_bytes"):
                    samples[metric, arm].append(row[metric])
        stats = {}
        for metric in ("ttft_ms","e2e_ms","tpot_ms"):
            a,b = (samples[metric,n] for n in ("control","candidate"))
            gains = [1-y/x for x,y in zip(a,b,strict=True)]
            reported=case["paired"][metric]
            assert isclose(median(gains),reported["paired_median_drop"],abs_tol=1e-12)
            assert sum(x>0 for x in gains)==reported["wins"]
            stats[metric] = dict(control=median(a), candidate=median(b), paired_fraction=median(gains),
                                 candidate_faster=sum(x>0 for x in gains))
        memory = {
            metric: {arm: max(samples[metric, arm]) for arm in ("control", "candidate")}
            for metric in ("peak_allocated_bytes", "peak_reserved_bytes", "materialized_bf16_bytes")
        }
        cases.append(dict(corpus=case["corpus"], input_tokens=len(case["input_ids"]),
                          stats=stats, generation_first_differences=generated_first_differences,
                          memory=memory))
    quality = {}
    for corpus, rows in by_corpus.items():
        quality[corpus] = dict(steps=len(rows), mean_reference_nll=fmean(r["reference_nll"] for r in rows),
            mean_candidate_nll=fmean(r["candidate_nll"] for r in rows),
            mean_kl=fmean(r["kl"] for r in rows), max_kl=max(r["kl"] for r in rows),
            max_abs=max(r["max_abs"] for r in rows), max_relative_l2=max(r["relative_l2"] for r in rows),
            argmax_matches=sum(r["reference_argmax"]==r["candidate_argmax"] for r in rows))
    return dict(policy=report["policy"], cases=cases, teacher_forced_quality=quality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.report.read_text())),indent=2,allow_nan=False))
