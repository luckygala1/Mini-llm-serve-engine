"""Audit output length and summarize same-context metrics by corpus."""
import json
import math
from pathlib import Path
from statistics import median

run = json.loads(Path("result.json").read_text())
reference = json.loads(Path("../20261128_rtx5090/mini.json").read_text())
for field in ("model_sha256", "config_sha256", "prompt_ids", "gemm_backend"):
    assert run[field] == reference[field]
cases = run["cases"]
assert len(cases) == 13 and len({c["prompt_sha256"] for c in cases}) == 13
sources = ("wikitext2", "code", "math")
modes = (("cuda","mlp"),("cuda","late32"),("mlp","late32"),("mlp","full_gdn"))
assert [c["source"] for c in cases] == ["repeated-control"] + [source for source in sources for _ in range(4)]
assert cases[0]["tokens"]["cuda"] == reference["trials"][0]["token_ids"]
summary = {}
for base, candidate in modes:
    key = f"{base}_vs_{candidate}"
    rows = []
    for case in cases:
        a, b = case["tokens"][base], case["tokens"][candidate]
        assert len(a) == len(b) == 20
        data = case["comparisons"][key]
        first = next((i for i, (lhs, rhs) in enumerate(zip(a, b)) if lhs != rhs), None)
        assert first == data["first_mismatch"]
        steps = data["same_context_steps"]
        assert len(steps) == (20 if first is None else first+1)
        assert all(math.isfinite(x) for r in steps for x in r.values())
        rows.append(dict(source=case["source"], row=case["row"], first_mismatch_zero_based=first,
                         prefill_relative_l2=steps[0]["relative_l2"],
                         max_relative_l2=max(r["relative_l2"] for r in steps),
                         prefill_kl=steps[0]["kl"], max_kl=max(r["kl"] for r in steps)))
    summary[key] = {}
    for source in (*sources,"all_corpus"):
        subset = [row for row in rows if row["source"] in (sources if source=="all_corpus" else (source,))]
        summary[key][source] = dict(cases=len(subset),
            whole_sequence_matches=sum(r["first_mismatch_zero_based"] is None for r in subset),
            median_prefill_relative_l2=median(r["prefill_relative_l2"] for r in subset),
            max_prefill_relative_l2=max(r["prefill_relative_l2"] for r in subset),
            max_same_context_relative_l2=max(r["max_relative_l2"] for r in subset),
            max_same_context_kl=max(r["max_kl"] for r in subset))
    summary[key]["rows"] = rows
print(json.dumps(summary, indent=2))
