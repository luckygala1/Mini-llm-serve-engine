"""Audit projection-level, residual and paired-request measurements."""
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(Path(path).read_text())


probe, sweep, ab = map(read, ("result.json", "late_layers.json", "late32_ab.json"))
for key in ("model_sha256","config_sha256","prompt_ids","gemm_backend"):
    assert probe[key] == sweep[key] == ab[key]
projections = probe["projection_stats"]
boundaries = probe["boundary_drift"]
assert len(projections) == 144 and len(boundaries) == 112
errors = {}
for key in ("original_vs_fp32","tensorcore_vs_fp32","tensorcore_vs_original"):
    values = [x[key]["relative_l2"] for x in projections.values()]
    errors[key] = dict(median=median(values), maximum=max(values))
tokens = probe["trials"][0]["token_ids"]
assert len(tokens) == 20
sweep_rows = []
for t in sweep["trials"]:
    steps = t["logits_by_step"]
    assert len(steps) == 20 and all(s["finite"] and s["same_argmax"] for s in steps)
    assert t["token_ids"] == tokens
    sweep_rows.append(dict(start_layer=t["first_enabled_layer"],
        projections=t["candidate_projections"] - 192, prefill=steps[0]["relative_l2"],
        max_relative_l2=max(s["relative_l2"] for s in steps)))
assert [t["start_layer"] for t in sweep_rows] == [64,56,48,40,32,0]
trials = ab["trials"]
assert len(trials) == 14 and [t["diagnostic"] for t in trials] == [True,True] + [False]*12
for t in trials:
    assert t["token_ids"] == tokens
    assert t["candidate_projections"] == (264 if t["candidate"] else 192)
pairs = [sorted(trials[i:i+2],key=lambda t:t["candidate"]) for i in range(2,14,2)]
assert all([t["candidate"] for t in pair] == [False, True] for pair in pairs)
metrics = {}
for k in ("ttft_ms","total_ms","tpot_steady_ms","peak_allocated_bytes"):
    drops = [100 * (1-b[k]/a[k]) for a,b in pairs]
    metrics[k] = dict(baseline=median(a[k] for a,b in pairs), candidate=median(b[k] for a,b in pairs),
                      median_paired_drop_pct=median(drops), paired_drop_pct=drops, wins=sum(d>0 for d in drops))
steps = ab["logits_by_step"]
assert len(steps)==20 and all(s["finite"] and s["argmax"] == [token]*2 for s,token in zip(steps,tokens))
print(json.dumps(dict(projection_errors=errors, late_layer_sweep=sweep_rows, metrics=metrics,
    paired_prefill_relative_l2=steps[0]["relative_l2"], paired_max_relative_l2=max(s["relative_l2"] for s in steps),
    paired_max_absolute=max(s["max_abs"] for s in steps)), indent=2))
