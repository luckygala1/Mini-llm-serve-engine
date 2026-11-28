"""Check complete teacher-forced coverage and summarize paired quality metrics."""
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles


def summarize(cases):
    rows = [row for case in cases for row in case["steps"]]
    nll_deltas = [
        fmean(row["nll_candidate"] - row["nll_baseline"] for row in case["steps"])
        for case in cases
    ]
    rng = Random(20261128)
    draws = [fmean(rng.choices(nll_deltas, k=len(cases))) for _ in range(10000)]
    percentiles = quantiles(draws, n=1000, method="inclusive")
    return dict(windows=len(cases), tokens=len(rows), baseline_nll=fmean(r["nll_baseline"] for r in rows),
        candidate_nll=fmean(r["nll_candidate"] for r in rows),
        delta_nll=fmean(nll_deltas),
        bootstrap95_delta_nll=[percentiles[24], percentiles[974]],
        mean_kl=fmean(r["kl"] for r in rows), max_kl=max(r["kl"] for r in rows),
        argmax_agreements=sum(a == b for a,b in (r["argmax"] for r in rows)),
        max_relative_l2=max(r["relative_l2"] for r in rows),
        max_abs=max(r["max_abs"] for r in rows))


def main():
    run = json.loads(Path("teacher.json").read_text())
    manifest = json.loads(Path("manifest.json").read_text())
    assert all(run[key] == manifest[key] for key in
               ("model_sha256", "config_sha256", "corpus_sha256", "loaded", "gpu", "torch"))
    assert run["complete"] and len(run["cases"]) == 72
    groups = defaultdict(list)
    sampled = defaultdict(list)
    for case in run["cases"]:
        size = len(case["input_ids"])
        assert size in (49,97)
        start, end = case["offset"], case["offset"]+size+20
        ranges = sampled[(case["source"],case["row"])]
        assert all(end <= a or start >= b for a,b in ranges)
        ranges.append((start,end))
        assert len(case["steps"]) == len(case["labels"]) == 20
        groups[(size,case["source"])].append(case)
    assert len(groups) == 6 and all(len(items)==12 for items in groups.values())
    report = {f"{size}/{source}": summarize(items) for (size,source),items in groups.items()}
    for size in (49, 97):
        report[f"{size}/all"] = summarize([case for (length,_),items in groups.items()
                                          if length==size for case in items])
    Path("quality_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
