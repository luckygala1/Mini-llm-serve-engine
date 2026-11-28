"""Verify recapture/rebind counts and recompute warmed paired latencies."""
import json
from pathlib import Path
from statistics import median

run = json.loads(Path("result.json").read_text())
baseline = json.loads(Path("../20261128_rtx5090/mini.json").read_text())
assert run["complete"]
for field in ("model_sha256","config_sha256","prompt_ids"):
    assert run[field] == baseline[field]
trials = run["trials"]
assert len(trials)==20
assert [i for i,t in enumerate(trials) if t["seed"]]==[0,7]
assert [i for i,t in enumerate(trials) if t["diagnostic"]]==list(range(7))
for t in trials:
    assert len(t["token_ids"])==20
    if t["prompt"]=="repeat128":
        assert t["token_ids"]==baseline["trials"][0]["token_ids"]
    recaptured = int(not t["reuse"] or t["seed"])
    assert [t["graph"][k] for k in ("captures","reuses","replays","eager_fallbacks")]==[recaptured,1-recaptured,19,1]
assert len(run["diagnostics"])==3
assert all(len(steps)==20 and all(r["finite"] and r["bitwise_equal"] for r in steps)
           for steps in run["diagnostics"].values())
pairs = [sorted(trials[i:i+2],key=lambda t:t["reuse"]) for i in range(8,20,2)]
assert all([t["reuse"] for t in p]==[False,True] for p in pairs)
assert all(a["prompt"]==b["prompt"] and a["token_ids"]==b["token_ids"] for a,b in pairs)


def summarize(group):
    out = {}
    for k in ("ttft_ms","first_decode_ms","steady_tpot_ms","total_ms","peak_bytes"):
        drops = [100*(1-b[k]/a[k]) for a,b in group]
        out[k] = dict(baseline=median(a[k] for a,b in group),reuse=median(b[k] for a,b in group),
            median_paired_drop_pct=median(drops), wins=sum(d>0 for d in drops), ratios=drops)
    return out


print(json.dumps(dict(all_pairs=summarize(pairs),by_prompt={
    name:summarize([(a,b) for a,b in pairs if a["prompt"]==name]) for name in run["diagnostics"]}),indent=2))
