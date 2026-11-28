"""Summarize forced-continuation KL and ground-truth NLL without mixing the old probes."""
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median


def read(path):
    return json.loads(Path(path).read_text())


run = read("result.json")
prior = read("../20261128_prefill_corpus_quality/result.json")
for k in ("model_sha256","config_sha256","dataset_sha256","gemm_backend"):
    assert run[k] == prior[k]
cases = run["cases"]
assert len(cases) == 38
assert len({r["prompt_sha256"] for r in cases}) == 38
sources = ("wikitext2", "code", "math")
modes = ("cuda_vs_mlp", "cuda_vs_late32", "cuda_vs_full_gdn", "mlp_vs_late32")
parts = {s: [c for c in cases if c["kind"]=="corpus" and c["source"]==s] for s in sources}
assert all(len(cases)==12 for cases in parts.values())
old = [c for c in cases if c["kind"]=="old_cuda_continuation"]
assert sorted(c["row"] for c in old) == [340,511]
for c in cases:
    assert len(c["teacher_ids"]) == 20 and set(c["comparisons"]) == set(modes)
    for steps in c["comparisons"].values():
        assert len(steps)==20
        for step in steps:
            assert step["kl"] >= -1.e-12 and all(math.isfinite(x) for x in step.values())
for row in old:
    previous, = [r for r in prior["cases"] if r["source"]=="wikitext2" and r["row"]==row["row"]]
    assert row["teacher_ids"] == previous["tokens"]["cuda"]
    assert row["prompt_sha256"] == previous["prompt_sha256"]


def summarize(cases, mode):
    steps = [r for c in cases for r in c["comparisons"][mode]]
    deltas = [mean(s["nll_candidate"]-s["nll_baseline"] for s in c["comparisons"][mode])
              for c in cases]
    rng = Random(20261128)
    draws = sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(4000))
    prefill_kl = [c["comparisons"][mode][0]["kl"] for c in cases]
    summary = dict(cases=len(cases), tokens=len(steps), nll_base=mean(r["nll_baseline"] for r in steps),
        nll_candidate=mean(r["nll_candidate"] for r in steps), nll_delta=mean(deltas),
        nll_delta_bootstrap_95=[draws[100],draws[3899]], ppl_ratio=math.exp(mean(deltas)),
        kl_mean=mean(r["kl"] for r in steps), kl_max=max(r["kl"] for r in steps),
        prefill_kl_median=median(prefill_kl), argmax_matches=sum(r["same_argmax"] for r in steps))
    return summary


all_corpus = [c for s in sources for c in parts[s]]
out = {m: {source:summarize(rows,m) for source,rows in
       [*parts.items(), ("all_corpus",all_corpus)]} for m in modes}
out["old_branch_probes"] = {
    c["row"]: {m: dict(kl_max_after_first_split=max(r["kl"] for r in c["comparisons"][m][7:]),
        argmax_matches_after_first_split=sum(r["same_argmax"] for r in c["comparisons"][m][7:]))
        for m in modes} for c in old}
print(json.dumps(out,indent=2))
