"""Verify microbenchmarks, pick the fastest exact 128-row variant and summarize model A/B."""
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(Path(path).read_text())


stages = {stage:read(stage + ".json") for stage in ("probe","unroll")}
assert stages["probe"]["model_sha256"] == stages["unroll"]["model_sha256"]
for stage, run in stages.items():
    assert run["gpu"] == stages["probe"]["gpu"] and run["torch"] == stages["probe"]["torch"]
    assert set(run["roles"]) == {"a","b"}
    for role, group in run["roles"].items():
        assert len(group["weights"]) == 4 and group["shape"] == [48,5120]
        assert [r["rows"] for r in group["results"]] == [64,96,128]
        for case in group["results"]:
            for name,times in case["samples_ms"].items():
                assert len(times) == (16 if stage=="probe" else 12) and min(times)>0
                assert all(x["bitwise_equal"] and x["max_abs"]==0 for x in case["correctness"][name])

final = stages["unroll"]
rows = [group["results"][-1] for group in final["roles"].values()]
variants = [name for name in rows[0]["samples_ms"] if name.startswith("bm8_bn16")]
best = min(variants, key=lambda name:sum(r["medians_ms"][name] for r in rows))
micro = {}
for role, group in final["roles"].items():
    micro[role] = {}
    for row in group["results"]:
        reductions = [100*(1-b/a) for a,b in zip(row["samples_ms"]["bn32"],row["samples_ms"][best])]
        micro[role][row["rows"]] = dict(baseline_ms=row["medians_ms"]["bn32"], candidate_ms=row["medians_ms"][best],
            median_drop_pct=median(reductions), wins=sum(x>0 for x in reductions), pairs=len(reductions))
summary = dict(selected=best, micro=micro)
if Path("model_ab.json").exists():
    run = read("model_ab.json")
    baseline = read("../20261128_rtx5090/mini.json")
    for k in ("model_sha256","config_sha256","prompt_ids"):
        assert run[k] == baseline[k]
    trials = run["trials"]
    assert len(trials)==14 and [t["diagnostic"] for t in trials]==[True]*2+[False]*12
    ids = baseline["trials"][0]["token_ids"]
    assert all(t["token_ids"]==ids and t["narrow_variant"]==best and t["candidate_projections"]==264
               and t["narrow_calls"]==(96 if t["candidate"] else 0) for t in trials)
    assert all(t["graph"]["captures"]==1 and t["graph"]["replays"]==19
               and t["graph"]["eager_fallbacks"]==1 for t in trials)
    steps = run["logits_by_step"]
    assert len(steps)==20 and all(r["finite"] and r["bitwise_equal"] and r["argmax"]==[i]*2
                                 for r,i in zip(steps,ids))
    pairs = [sorted(trials[i:i+2], key=lambda r:r["candidate"]) for i in range(2,14,2)]
    assert all([t["candidate"] for t in pair]==[False,True] for pair in pairs)
    model = {}
    for k in ("ttft_ms","total_ms","tpot_steady_ms","peak_allocated_bytes"):
        drop = [100*(1-b[k]/a[k]) for a,b in pairs]
        model[k] = dict(baseline=median(a[k] for a,b in pairs),candidate=median(b[k] for a,b in pairs),
                        median_paired_drop_pct=median(drop),wins=sum(x>0 for x in drop),paired_drop_pct=drop)
    summary["model"] = model
print(json.dumps(summary,indent=2))
